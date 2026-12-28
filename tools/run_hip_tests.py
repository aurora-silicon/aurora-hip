#!/usr/bin/env python3
"""Compile and run standalone AMD hip-tests translation units against Aurora HIP."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile

HIPCC = Path(__file__).resolve().with_name("hipcc")
RTC = HIPCC.with_name("hiprtc-compile")
DEFAULT_SUITES = (
    "errorHandling,stream,event,device,context,synchronization,callback,memory,"
    "graph,kernel,atomics,syncthreads,threadfence,warp,math,rtc,module,occupancy,"
    "executionControl,launchBounds,complex,vector_types,channelDescriptor,virtualMemoryManagement"
)
COMMON_IMPL = ("error_handling_common", "hip_module_common", "execution_control_common")
ARCH = "gfx1151"  # Match hip_clang_spv's front end for upstream feature selection.

# Evaluate platform branches, lists and helper membership with CMake itself.
# Only record source sets. No ROCm installation or upstream build is needed.
DISCOVERY = r"""
cmake_minimum_required(VERSION 3.20)
set(HIP_PLATFORM amd)
set(BUILD_SHARED_LIBS ON)
set(OFFLOAD_ARCH_STR "--offload-arch=${arch}")
foreach(cmd IN ITEMS add_dependencies add_library
    add_test add_compile_definitions catch_discover_tests find_package find_library
    find_path set_property set_target_properties
    target_compile_definitions target_compile_options target_include_directories
    target_link_libraries target_link_options)
  cmake_language(EVAL CODE "function(${cmd})\nendfunction()")
endforeach()
# Record device compilation and shared-library commands without executing
# them. Both OUTPUT commands and custom targets use the same -o syntax.
function(set_source_files_properties)
  if("-fgpu-default-stream=per-thread" IN_LIST ARGN)
    foreach(file IN LISTS ARGN)
      if(file STREQUAL "PROPERTIES")
        break()
      endif()
      file(APPEND per_thread "${CMAKE_CURRENT_SOURCE_DIR}/${file}\n")
    endforeach()
  endif()
endfunction()
function(record_artifact)
  set(previous "")
  foreach(arg IN LISTS ARGN)
    if(previous STREQUAL "-o" AND arg MATCHES "[.](code|co|hsaco|spv|so|s)$")
      get_filename_component(output "${arg}" NAME)
    elseif(arg MATCHES "[.](cc|cpp|hip|cu)$")
      get_filename_component(input "${arg}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    elseif(arg STREQUAL "COMMAND")
      unset(input)
      unset(output)
    endif()
    if(input AND output)
      file(APPEND artifacts "${suite}|${output}|${input}\n")
      unset(input)
      unset(output)
    endif()
    set(previous "${arg}")
  endforeach()
endfunction()
function(add_custom_command)
  record_artifact(${ARGN})
endfunction()
function(add_custom_target)
  record_artifact(${ARGN})
endfunction()
function(hip_add_exe_to_target)
  cmake_parse_arguments(t "" "NAME;TEST_TARGET_NAME;PLATFORM;COMPILE_OPTIONS"
    "TEST_SRC;LINKER_LIBS;COMMON_SHARED_SRC;PROPERTY" ${ARGN})
  file(APPEND manifest "${suite}|${t_TEST_SRC}|${t_COMMON_SHARED_SRC}\n")
endfunction()
function(add_executable name)
  set(src ${ARGN})
  list(FILTER src INCLUDE REGEX "^[^/]+[.]cc$")
  if("$<TARGET_OBJECTS:Main_Object>" IN_LIST ARGN OR "../../hipTestMain/main.cc" IN_LIST ARGN)
    file(APPEND manifest "${suite}|${src}|\n")
  elseif(src)
    file(APPEND companions "${suite}|${name}|${src}\n")
  endif()
endfunction()
function(scan suite)
  set(CMAKE_CURRENT_SOURCE_DIR "${unit}/${suite}")
  set(CMAKE_CURRENT_BINARY_DIR "${CMAKE_BINARY_DIR}/${suite}")
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt" code)
  # 7ec62e8 overwrites GraphsTest2's list while defining the prefetch variant.
  if(suite STREQUAL "graph" AND code MATCHES "TEST_KERNEL_ARG_PREFETCH_SRC")
    string(REPLACE "set(TEST_SRC hipSimpleGraphWithKernel.cc)"
      "set(TEST_KERNEL_ARG_PREFETCH_SRC hipSimpleGraphWithKernel.cc)" code "${code}")
  endif()
  cmake_language(EVAL CODE "${code}")
endfunction()
file(WRITE manifest "")
file(WRITE companions "")
file(WRITE artifacts "")
file(WRITE per_thread "")
foreach(s IN LISTS suites)
  scan("${s}")
endforeach()
"""


@dataclass(frozen=True)
class Test:
    source: Path
    helpers: tuple[Path, ...]
    companions: tuple[tuple[str, Path], ...]
    artifacts: tuple[tuple[str, Path], ...]
    shared: bool  # Loads the runtime or a HIP library with dlopen.


def discover(unit, suites, limit, work):
    for suite in suites:
        if not re.fullmatch(r"[\w+]+", suite) or not (unit / suite / "CMakeLists.txt").is_file():
            raise ValueError(f"unknown unit suite: {suite!r}")
    script = work / "discover.cmake"
    script.write_text(DISCOVERY)
    checked(["cmake", f"-Dunit={unit}", f"-Darch={ARCH}", "-Dsuites=" + ";".join(suites),
             "-P", script], work)
    companions = {suite: {} for suite in suites}
    for line in (work / "companions").read_text().splitlines():
        suite, name, source = line.split("|")
        companions[suite][name] = unit / suite / source
    artifacts = {suite: {} for suite in suites}
    for line in (work / "artifacts").read_text().splitlines():
        suite, name, source = line.split("|")
        artifacts[suite][name] = Path(source)
    groups = {suite: {} for suite in suites}
    for line in (work / "manifest").read_text().splitlines():
        suite, sources, common = line.split("|")
        base = unit / suite
        for name in sources.split(";"):
            # Some target lists also contain implementations without Catch cases.
            if not name.endswith(".cc") or Path(name).stem in COMMON_IMPL:
                continue
            source = base / name
            helpers = [base / h for h in common.split(";") if h]
            code = source.read_text()
            # A suite-local header may pull in another common implementation
            # and mention module paths absent from the test itself.
            for header in re.findall(r'^\s*#include\s*"([\w.]+\.hh)"', code, re.M):
                if (base / header).is_file():
                    code += (base / header).read_text()
            for stem in COMMON_IMPL:
                if f"{stem}.hh" in code:
                    helpers.append(base / f"{stem}.cc")
            if name == "hiprtcComplrOptnTesting.cc":
                helpers.extend([base / "RtcFunctions.cpp", base / "RtcUtility.cpp"])
            if re.search(r"launchKernel\s*\(\s*Set\s*,", code):
                helpers.append(unit.parent / "kernels/Set.cpp")
            children = tuple((target, src) for target, src in companions[suite].items()
                             if f'"{target}"' in code)
            references = code + "".join(src.read_text() for _, src in children)
            files = tuple((output, src) for output, src in artifacts[suite].items()
                          if output in references)
            shared = "libamdhip64.so" in code or any(out.endswith(".so") for out, _ in files)
            groups[suite][name] = Test(source, tuple(dict.fromkeys(helpers)), children, files, shared)
    tests = []
    for suite, group in groups.items():
        if not group:
            print(f"{suite}: no AMD Linux .cc test targets", file=sys.stderr)
        tests.extend(group[key] for key in sorted(group)[:limit])
    if not tests:
        raise ValueError("no standalone tests selected")
    return tests


def run(command, cwd, timeout=None, env=None):
    # A test can fork subprocesses. Kill the whole group on timeout, and bound
    # diagnostic memory even for a verbose failure in a generated Catch macro.
    with tempfile.TemporaryFile(dir=cwd) as log:
        with subprocess.Popen(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                              start_new_session=True) as child:
            try:
                code = child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                return None, f"timeout after {timeout:g}s"
        log.seek(0)
        return code, log.read(2**20).decode(errors="replace")


def checked(command, work):
    code, log = run(command, work)
    if code:
        raise RuntimeError(f"{command[0]} failed ({code})\n{log}")


def messages(log, code, runtime=False):
    lines = [line.strip() for line in log.splitlines() if line.strip()]
    if runtime:
        # Catch's compact reporter prints a complete assertion on a single line.
        errors = [re.sub(r"^.*?:\d+(?::\d+)?: ", "", line) for line in lines
                  if re.search(r"failed:|fatal error|exception|assertion .*failed", line, re.I)]
    else:
        errors = re.findall(r"^(?:.*?: )?(?:fatal )?error: (.+)$", log, re.M)
        undefined = re.findall(r"^.*?(undefined reference to .+)$", log, re.M)
        if undefined:
            errors = undefined
        if not errors:
            errors = re.findall(r"^(?:hipcc|hip_clang_spv): (?:/.*?\.(?:cc|cpp): )?(.+)$", log, re.M)
    return list(dict.fromkeys(errors or lines[-1:] or [f"exit {code}"]))


class Runner:
    def __init__(self, args, work):
        self.args = args
        self.work = work
        self.catch = args.hip_tests / "catch"
        self.lib = args.catch2 / "lib/libCatch2.a"
        self.archive = work / "libhipTestMain.a"
        includes = [work, args.catch2 / "include", work / "include",
                    self.catch / "kernels", self.catch / "external/picojson"]
        self.flags = ["-std=c++17", "-pthread", "-D__HIP_PLATFORM_AMD__=1",
                      f'-DKERNELS_PATH="{self.catch}/kernels/"', f'-DHIP_HIPCC_EXECUTABLE="{HIPCC}"',
                      *[f"-I{path}" for path in includes]]
        if "clang" in os.environ["CXX"]:
            self.flags += ["-ferror-limit=0", "-fno-caret-diagnostics"]
        self.per_thread = set((work / "per_thread").read_text().splitlines())
        self.support = {}
        self.artifacts = {}
        self.env = dict(os.environ, AURORA_HIPRTC_COMPILER=str(RTC))
        self.shared_env = None  # Link environment for tests that use dlopen.

    def shared_runtime(self):
        # dlopen clients must see the same runtime as the linked executable,
        # as with ROCm. A static archive cannot provide that, so build a shared
        # one next to it. Parallel runs may use the same build directory.
        args = self.args
        shared = args.build_dir / "libaurora_hip.so"
        if not shared.is_file():
            build = args.build_dir / "hip-tests-shared"
            build.mkdir(exist_ok=True)
            with (build / "lock").open("w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                env = {k: v for k, v in os.environ.items() if k != "CXX"}
                for command in (["cmake", "-S", HIPCC.parent.parent, "-B", build, "-DBUILD_SHARED_LIBS=ON",
                                 "-DCMAKE_BUILD_TYPE=Release"],
                                ["cmake", "--build", build, "--target", "aurora_hip", "-j", str(args.jobs)]):
                    code, log = run(command, self.work, env=env)
                    if code:
                        raise RuntimeError(f"shared runtime build failed\n{log}")
                # Isolate this run from a later rebuild.
                shared = Path(shutil.copy2(build / "libaurora_hip.so", self.work / "libaurora_hip.so"))
        (self.work / "libamdhip64.so").symlink_to(shared)
        self.env["LD_LIBRARY_PATH"] = os.pathsep.join(
            [str(self.work), *filter(None, [os.environ.get("LD_LIBRARY_PATH")])])
        self.shared_env = dict(os.environ, AURORA_HIP_BUILD_DIR=str(shared.parent))

    def compile(self, source, obj, host=False, defines=()):
        backend = ["--clang-spv"] if self.args.backend == "clang-spv" and not host else []
        mode = "c++" if host else "hip"
        includes = list(defines)
        if str(source) in self.per_thread:
            includes.append("-DHIP_API_PER_THREAD_DEFAULT_STREAM=1")
        if source.name == "hipGetFuncBySymbol_exe.cc":
            includes += ["-include", "cstdio"]
        if source.name in ("loadlib_rtc.cc", "rtc_coop.cc"):
            # libstdc++ 15 enables its assertions by default without -O.
            # Upstream indexes a reserved but empty vector in the first test
            # and passes a wrapped unsigned range to a distribution in the other.
            includes.append("-D_GLIBCXX_NO_ASSERTIONS")
        if not self.args.raw_headers and source.name in ("hipStreamSynchronize.cc", "hipModule.cc"):
            # The launch scanner needs three adjacent closing chevrons.
            # Also keep the module test's generated source private to its run.
            text = source.read_text().replace("hip::nullStream> > >", "hip::nullStream>>>")
            text = text.replace("/tmp/vcpy_kernel.cpp", "./vcpy_kernel.cpp")
            includes.append(f"-I{source.parent}")
            source = obj.parent / source.name
            source.write_text(text)
        cmd = [HIPCC, *backend, "-x", mode, *self.flags, *includes, "-c", source, "-o", obj]
        code, log = run(cmd, self.work)
        if code and backend and "no top-level HIP kernels found" in log:
            return self.compile(source, obj, host=True, defines=defines)
        return messages(log, code) if code else []

    def artifact(self, key, output):
        source, suffix = key
        if suffix == ".s":
            # The assembly companion is inspected as text for AMD code
            # object metadata. It is never loaded by the Vulkan runtime.
            code, log = run(["clang++", "--cuda-device-only", f"--offload-arch={ARCH}",
                             "--rocm-path=/opt/rocm", "-nogpulib", "-mcode-object-version=5",
                             "-S", "-x", "hip", source, "-o", output], self.work)
        elif suffix == ".so":
            flags = ["--clang-spv"] if self.args.backend == "clang-spv" else []
            code, log = run([HIPCC, *flags, "-x", "hip", *self.flags, "-include", "cstdio", "-fPIC", "-shared",
                             source, "-o", output], self.work, env=self.shared_env)
        else:
            with source.open("rb") as data, output.open("wb") as bundle:
                result = subprocess.run([RTC, "--module", f"-I{source.parent}",
                                         f"-I{self.work / 'include'}"], stdin=data, stdout=bundle,
                                        stderr=subprocess.PIPE, cwd=self.work)
            code, log = result.returncode, result.stderr.decode(errors="replace")
        return output, messages(log, code) if code else []

    def prepare(self, tests, pool):
        # hipvk cannot see the dependent launch in this shared template and
        # clang-spv passes included headers directly to the host compiler.
        # Keep the original assertions and argument validation in both modes.
        headers = shutil.copytree(self.catch / "include", self.work / "include",
                                  copy_function=shutil.copyfile)
        common = headers / "hip_test_common.hh"
        code = common.read_text()
        # Aurora's host stub for a kernel takes the launch configuration first
        # and returns a status. Match both so upstream's exact comparison of
        # the kernel's own argument types still applies.
        expected = "template <typename... FArgs> std::tuple<FArgs...> getExpectedArgs(void(FArgs...)){};"
        if expected in code and not self.args.raw_headers:
            code = code.replace(expected, expected + """
template <typename... FArgs> std::tuple<FArgs...> getExpectedArgs(
    hipError_t(dim3, dim3, size_t, hipStream_t, FArgs...)) { return {}; }
""")
            common.write_text(code)
        launch = "kernel<<<numBlocks, numThreads, memPerBlock, stream>>>("
        if launch in code and not self.args.raw_headers:
            print("Using hipLaunchKernelGGL for HipTest::launchKernel", file=sys.stderr)
            common.write_text(code.replace(launch, "hipLaunchKernelGGL(kernel, numBlocks, "
                                           "numThreads, memPerBlock, stream, "))
        if not self.args.raw_headers:
            # 7ec62e8 calls both optional checks but omits their definitions.
            # Preserve the upstream thread-local reporting and early returns.
            with common.open("a") as stream:
                for check in ("HIP_CHECK", "REQUIRE"):
                    if not re.search(rf"#\s*define\s+{check}_OPT_THREAD\b", code):
                        stream.write(f"\n#ifndef {check}_OPT_THREAD\n"
                                     f"#define {check}_OPT_THREAD(threaded, expr) do {{ "
                                     f"if (threaded) {{ {check}_THREAD(expr); }} "
                                     f"else {{ {check}(expr); }} }} while (0)\n#endif\n")
            memcpy = headers / "memcpy1d_tests_common.hh"
            if memcpy.exists():
                text = memcpy.read_text()
                if ("WaitForHostRelease<<<" in text and
                        not any("void WaitForHostRelease(" in h.read_text()
                                for h in headers.glob("*.hh"))):
                    marker = "template <typename F>\nvoid MemcpySyncBehaviorCheck"
                    memcpy.write_text(text.replace(marker, """
static __global__ void WaitForHostRelease(int* flag) {
  // A host write may remain invisible to a device-scoped atomic load.
  // Bound the wait to avoid triggering the GPU watchdog in that case.
  for (unsigned i = 0; i < 65536u && !__atomic_load_n(flag, __ATOMIC_ACQUIRE); ++i)
    __builtin_amdgcn_s_sleep(1);
}

""" + marker, 1))
        config = self.catch / "config"
        checked([sys.executable, "-B", config / "parse_config.py", config / "configs",
                 "amd", "linux", ARCH, "hip_test_config.hh", "hip_test_parameters.hh"], self.work)
        if self.args.probe_only:
            return
        if not self.lib.is_file():
            raise ValueError(f"missing {self.lib}")
        if not any((self.args.build_dir / f"libaurora_hip.{ext}").is_file() for ext in ("so", "a")):
            raise ValueError(f"missing Aurora HIP runtime in {self.args.build_dir}")
        main = [self.catch / "hipTestMain" / f"{name}.cc" for name in
                ("hip_test_context", "hip_test_features", "hip_test_listener", "hip_test_params", "main")]
        objects = [self.work / src.with_suffix(".o").name for src in main]
        results = pool.map(lambda src, obj: self.compile(src, obj, host=True), main, objects)
        failures = [f"{src.name}: " + "\n  ".join(errors[:12])
                    for src, errors in zip(main, results) if errors]
        if failures:
            raise RuntimeError("hipTestMain failed to compile. Try --probe-only.\n" + "\n".join(failures))
        checked(["ar", "rcs", self.archive, *objects], self.work)
        helpers = sorted({h for test in tests for h in test.helpers} |
                         {h for test in tests for _, h in test.companions})
        objects = [self.work / f"helper-{i}.o" for i in range(len(helpers))]
        for src, obj, errors in zip(helpers, objects, pool.map(self.compile, helpers, objects)):
            self.support[src] = (obj, errors)
        if any(test.shared for test in tests):
            self.shared_runtime()
        # Architecture and compression variants share Aurora's portable image.
        keys = sorted({(src, Path(name).suffix) for test in tests for name, src in test.artifacts})
        outputs = [self.work / f"artifact-{i}" for i in range(len(keys))]
        self.artifacts = dict(zip(keys, pool.map(self.artifact, keys, outputs)))

    def test(self, test):
        source = test.source
        result = {"suite": source.parent.name, "source": source.name}
        with tempfile.TemporaryDirectory(dir=self.work) as directory:
            cwd = Path(directory)
            obj = cwd / "test.o"
            errors = self.compile(source, obj)
            if errors:
                return dict(result, status="CompileFail", messages=errors)
            if self.args.probe_only:
                return dict(result, status="Compiled")
            helpers = []
            for src in test.helpers:
                helper, errors = self.support[src]
                if errors:
                    return dict(result, status="CompileFail", helper=src.name, messages=errors)
                helpers.append(helper)
            for name, src in test.companions:
                child, errors = self.support[src]
                if not errors:
                    code, log = run([HIPCC, child, "-pthread", "-o", cwd / name], cwd)
                    if code:
                        errors = messages(log, code)
                if errors:
                    return dict(result, status="CompileFail", helper=src.name, messages=errors)
            for name, src in test.artifacts:
                output, errors = self.artifacts[src, Path(name).suffix]
                if errors:
                    return dict(result, status="CompileFail", helper=src.name, messages=errors)
                shutil.copyfile(output, cwd / name)
            exe = cwd / source.stem
            # Keep the static registration in hip_test_listener.cc alive.
            link = [HIPCC, obj, *helpers, self.work / "hip_test_listener.o", self.archive,
                    self.lib, "-pthread", "-ldl", "-lrt", "-o", exe]
            if result["suite"] == "memory":
                link.append("-lnuma")
            env = self.shared_env if test.shared else None
            code, log = run(link, cwd, env=env)
            if code:
                return dict(result, status="CompileFail", messages=messages(log, code))
            if source.name == "hipSquareGenericTarget.cc":
                # Upstream starts a second build of this test restricted to
                # generic targets. Aurora's image is the same for every target.
                child = cwd / "child.o"
                errors = self.compile(source, child, defines=("-DNO_GENERIC_TARGET_ONLY_TEST",))
                if not errors:
                    link[1], link[-1] = child, cwd / "hipSquareGenericTargetOnly"
                    code, log = run(link, cwd)
                    errors = messages(log, code) if code else []
                if errors:
                    return dict(result, status="CompileFail", messages=errors)
            if result["suite"] == "rtc":
                for name in ("saxpy.h", "headers", "RtcConfig.json"):
                    (cwd / name).symlink_to(source.parent / name)
            if result["suite"] == "module":
                for name in ("not_a_module.txt", "empty_file.txt"):
                    if (source.parent / name).is_file():
                        shutil.copyfile(source.parent / name, cwd / name)
            if result["suite"] == "dynamicLoading" and (source.parent / "vecadd.cc").is_file():
                shutil.copyfile(source.parent / "vecadd.cc", cwd / "vecadd.cc")
            code, log = self.execute(exe, cwd)
            status = {0: "PASS", 4: "SKIP"}.get(code, "FAIL")
            result.update(status=status, exit_code=code)
            if status == "FAIL":
                result["messages"] = messages(log, code, runtime=True)
            return result

    def execute(self, exe, cwd):
        command = [exe, "--reporter", "compact", "--colour-mode", "none"]
        if exe.name == "hiprtcComplrOptnTesting":
            # Over 100 compilations. Upstream's CTest gives each case its own
            # process and time limit, so do the same here.
            cases = re.findall(r"HIP_TEST_CASE\((\w+)\)",
                               (self.catch / "unit/rtc" / f"{exe.name}.cc").read_text())
            with ThreadPoolExecutor(min(4, self.args.jobs)) as pool:
                results = list(pool.map(lambda case: run([*command, case], cwd, self.args.timeout,
                                                         self.env), cases))
            failed = [(code, f"{case}: {log}") for case, (code, log) in zip(cases, results)
                      if code not in (0, 4)]
            if failed:
                return failed[0][0], "\n".join(log for _, log in failed)
            return (4 if all(code == 4 for code, _ in results) else 0), ""
        if exe.name != "hipGraphCollapseSmallKernels":
            return run(command, cwd, self.args.timeout, self.env)
        # Upstream's two CTest entries must set different flags before HIP init.
        skipped = True
        for mode, case in (("0", "SingleStream"), ("2", "MultiStream_Mode2")):
            env = dict(self.env, DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=mode,
                       DEBUG_HIP_GRAPH_MIN_OVERLAP="2", DEBUG_HIP_GRAPH_DOT_PRINT="2")
            code, log = run([*command, "Unit_hipGraph_CollapseSmallKernels_" + case],
                            cwd, self.args.timeout, env)
            if code not in (0, 4):
                return code, log
            skipped &= code == 4
        return (4 if skipped else 0), ""


def report(args, suites, results):
    columns = ["Suite", "Total", "Compiled", "Passed", "Skipped", "RuntimeFail", "CompileFail"]
    rows = []
    summary = {}
    for suite in [*suites, "TOTAL"]:
        counts = Counter(r["status"] for r in results if suite == "TOTAL" or r["suite"] == suite)
        total = sum(counts.values())
        row = [suite, total, total - counts["CompileFail"], counts["PASS"], counts["SKIP"],
               counts["FAIL"], counts["CompileFail"]]
        summary[suite] = dict(zip(columns[1:], row[1:]))
        rows.append(list(map(str, row)))
    widths = [max(map(len, col)) for col in zip(columns, *rows)]
    for row in [columns, *rows]:
        print(" | ".join(v.ljust(w) if i == 0 else v.rjust(w)
                         for i, (v, w) in enumerate(zip(row, widths))))
    histograms = {}
    for status, title in (("CompileFail", "Compiler/linker"), ("FAIL", "Runtime")):
        counts = Counter(m for r in results if r["status"] == status for m in r["messages"])
        histograms[status] = dict(counts.most_common())
        if counts:
            print(f"\n{title} diagnostics (files affected, top 25)")
            for message, count in counts.most_common(25):
                print(f"{count:5}  {message}")
    if args.json:
        output = dict(backend=args.backend, probe_only=args.probe_only, raw_headers=args.raw_headers,
                      jobs=args.jobs, timeout=args.timeout, max_per_suite=args.max_per_suite,
                      summary=summary, diagnostics=histograms, results=results)
        args.json.write_text(json.dumps(output, indent=2) + "\n")
    return int(any(histograms.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("--hip-tests", "--catch2", "--build-dir"):
        parser.add_argument(option, required=True, type=lambda s: Path(s).resolve())
    parser.add_argument("--suites", default=DEFAULT_SUITES, help="comma-separated suite names or all")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=25, help="seconds per test executable")
    parser.add_argument("--backend", choices=("clang-spv", "hipvk"), default="hipvk")
    parser.add_argument("--max-per-suite", type=int)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--raw-headers", action="store_true",
                        help="leave the upstream dependent triple-chevron launch unchanged")
    parser.add_argument("--probe-only", action="store_true",
                        help="compile each test to an object without hipTestMain, helpers or execution")
    args = parser.parse_args()
    if args.jobs <= 0 or args.timeout <= 0 or (args.max_per_suite is not None and args.max_per_suite <= 0):
        parser.error("jobs, timeout and max-per-suite must be positive")
    unit = args.hip_tests / "catch/unit"
    suites = (sorted(p.parent.name for p in unit.glob("*/CMakeLists.txt")) if args.suites == "all"
              else list(dict.fromkeys(s.strip() for s in args.suites.split(","))))
    if not (args.catch2 / "include/catch2/catch_all.hpp").is_file():
        parser.error("--catch2 must point to the Catch2 installation prefix")
    os.environ.setdefault("CXX", "clang++")
    os.environ.update(AURORA_HIP_BUILD_DIR=str(args.build_dir), AURORA_HIP_CLANG_SPV="0",
                      PYTHONDONTWRITEBYTECODE="1", LC_ALL="C")
    with tempfile.TemporaryDirectory(prefix="aurora-hip-tests-") as directory:
        work = Path(directory)
        os.environ["TMPDIR"] = directory
        tests = discover(unit, suites, args.max_per_suite, work)
        mode = "compile probe" if args.probe_only else "compile and run"
        print(f"{mode} ({args.backend}), files={len(tests)}, jobs={args.jobs}", file=sys.stderr)
        runner = Runner(args, work)
        with ThreadPoolExecutor(args.jobs) as pool:
            runner.prepare(tests, pool)
            results = list(pool.map(runner.test, tests))
    return report(args, suites, results)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(f"hip-tests: {exc}")
