"""Run with PYTHONPATH=<cmake-build> python -m unittest torch_aurora/tests/test_stream_pool.py.

Verifies bounded HIP stream pool ownership, lazy creation, public stream
creation (``torch.Stream`` / ``torch_aurora.Stream``), production global-pool
dispatch (``torch.futures.Future``), explicit stream correctness, graph capture
avoidance/lifetimes, default stream preservation, and multi-threaded safety.
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import threading
import unittest

import torch

import torch_aurora as au


def _native_handle(stream) -> int | None:
    attr = getattr(stream, "native_handle", None)
    if attr is None:
        return None
    return int(attr()) if callable(attr) else int(attr)


def _run_fresh_python(snippet: str) -> dict:
    env = os.environ.copy()
    pkg_parent = str(Path(au.__file__).resolve().parent.parent)
    existing = env.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p]
    if pkg_parent not in parts:
        parts.append(pkg_parent)
        env["PYTHONPATH"] = os.pathsep.join(parts)
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(snippet)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Subprocess failed (rc={proc.returncode})\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    return json.loads(lines[-1])


class StreamPoolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not au.is_available():
            raise unittest.SkipTest("requires Aurora")

    def setUp(self):
        au.set_stream(au.default_stream())
        gc.collect()
        au.empty_cache()
        self.initial = au.memory_allocated()
        self.fallbacks = au.cpu_fallback_count()

    def tearDown(self):
        au.set_stream(au.default_stream())
        au.synchronize()
        self.assertEqual(au._C.stream_pool_stats()["active_captures"], 0)
        self.assertEqual(au.cpu_fallback_count(), self.fallbacks)
        # The test frame (including its last Future and graph outputs) must
        # have returned before checking outstanding allocation ownership.
        gc.collect()
        au.empty_cache()
        self.assertLessEqual(au.memory_allocated(), self.initial)

    def test_lazy_creation_default_stream_only(self):
        data = _run_fresh_python(
            """
            import json
            import torch
            import torch_aurora as au

            au.strict_mode(True)
            after_import = au._C.stream_pool_stats()

            default = au.default_stream()
            current = au.current_stream()
            assert default == current
            assert default.stream_id == 0
            after_query = au._C.stream_pool_stats()

            x = torch.ones(16, device="aurora")
            val = float(x.cpu().sum().item())
            assert val == 16.0
            after_default_op = au._C.stream_pool_stats()
            assert au.cpu_fallback_count() == 0

            print(json.dumps({
                "after_import": after_import,
                "after_query": after_query,
                "after_default_op": after_default_op,
            }))
            """
        )
        for stage in ("after_import", "after_query"):
            self.assertEqual(data[stage]["default_created"], 0)
            self.assertEqual(data[stage]["pooled_created"], 0)
            self.assertEqual(data[stage]["total_created"], 0)
        self.assertEqual(data["after_default_op"]["default_created"], 1)
        self.assertEqual(data["after_default_op"]["pooled_created"], 0)
        self.assertEqual(data["after_default_op"]["total_created"], 1)

    def test_lazy_creation_explicit_and_priority_slots(self):
        data = _run_fresh_python(
            """
            import json
            import torch
            import torch_aurora as au

            au.strict_mode(True)
            s0 = torch.Stream(device="aurora")
            s1 = au.Stream()
            s2 = torch.Stream(device="aurora", priority=0)
            after_three = au._C.stream_pool_stats()
            normal_ids = [s0.stream_id, s1.stream_id, s2.stream_id]
            assert len(set(normal_ids)) == 3
            assert all(sid != 0 for sid in normal_ids)

            with au.stream(s0):
                y = torch.full((16,), 3.0, device="aurora") + 1.0
                val = float(y.cpu().sum().item())
                s0.synchronize()
            assert val == 64.0
            after_explicit_op = au._C.stream_pool_stats()

            h0 = torch.Stream(device="aurora", priority=-1)
            h1 = au.Stream(priority=-2)
            after_high = au._C.stream_pool_stats()
            high_ids = [h0.stream_id, h1.stream_id]
            assert len(set(high_ids)) == 2
            assert set(high_ids).isdisjoint(normal_ids)
            assert au.cpu_fallback_count() == 0

            print(json.dumps({
                "after_three": after_three,
                "after_explicit_op": after_explicit_op,
                "after_high": after_high,
            }))
            """
        )
        self.assertEqual(data["after_three"]["default_created"], 0)
        self.assertEqual(data["after_three"]["normal_priority_created"], 3)
        self.assertEqual(data["after_three"]["high_priority_created"], 0)
        self.assertEqual(data["after_three"]["low_priority_created"], 0)
        self.assertEqual(data["after_three"]["pooled_created"], 3)

        # Running work solely on explicit streams must not eagerly create default stream.
        self.assertEqual(data["after_explicit_op"]["default_created"], 0)
        self.assertEqual(data["after_explicit_op"]["normal_priority_created"], 3)

        self.assertEqual(data["after_high"]["default_created"], 0)
        self.assertEqual(data["after_high"]["normal_priority_created"], 3)
        self.assertEqual(data["after_high"]["high_priority_created"], 2)
        self.assertEqual(data["after_high"]["low_priority_created"], 0)
        self.assertEqual(data["after_high"]["pooled_created"], 5)

    def test_lazy_creation_and_bounds_via_global_pool_futures(self):
        data = _run_fresh_python(
            """
            import json
            import torch
            import torch_aurora as au

            au.strict_mode(True)
            pool_size = au._C.stream_pool_stats()["pool_size"]

            def run_future(value):
                seen = []
                fut = torch.futures.Future(devices=[torch.device("aurora:0")])

                def cb(f):
                    seen.append(au.current_stream().stream_id)
                    return f.wait() + 1.0

                child = fut.then(cb)
                fut.set_result(torch.full((8,), float(value), device="aurora"))
                out = child.wait()
                assert float(out.cpu()[0].item()) == float(value + 1.0)
                return seen[0]

            first_two = [run_future(0), run_future(1)]
            after_two = au._C.stream_pool_stats()

            all_ids = set(first_two)
            for i in range(2, pool_size * 3):
                all_ids.add(run_future(i))
            after_many = au._C.stream_pool_stats()
            assert au.cpu_fallback_count() == 0

            print(json.dumps({
                "pool_size": pool_size,
                "first_two": first_two,
                "after_two": after_two,
                "after_many": after_many,
                "unique_count": len(all_ids),
                "has_zero": 0 in all_ids,
            }))
            """
        )
        pool_size = data["pool_size"]
        self.assertEqual(len(set(data["first_two"])), 2)
        self.assertEqual(data["after_two"]["normal_priority_created"], 2)
        self.assertEqual(data["after_two"]["high_priority_created"], 0)
        self.assertEqual(data["after_two"]["low_priority_created"], 0)
        self.assertEqual(data["after_many"]["normal_priority_created"], pool_size)
        self.assertEqual(data["after_many"]["pooled_created"], pool_size)
        self.assertEqual(data["unique_count"], pool_size)
        self.assertFalse(data["has_zero"])

    def test_public_stream_creation_bounded_reuse_and_priorities(self):
        pool_size = au._C.stream_pool_stats()["pool_size"]
        default = au.default_stream()
        default_handle = _native_handle(default)
        self.assertEqual(default.stream_id, 0)

        # A full cycle of pool_size consecutive creations yields pool_size distinct streams.
        cycle = [
            torch.Stream(device="aurora") if i % 2 == 0 else au.Stream()
            for i in range(pool_size)
        ]
        cycle_ids = [s.stream_id for s in cycle]
        self.assertEqual(len(set(cycle_ids)), pool_size)
        self.assertNotIn(0, cycle_ids)
        for s in cycle:
            self.assertNotEqual(s, default)
            handle = _native_handle(s)
            if handle is not None:
                self.assertEqual(handle, s.stream_id)
                if default_handle is not None:
                    self.assertNotEqual(handle, default_handle)

        # Repeated creation well beyond pool_size reuses the exact bounded pool.
        extra_ids = {
            (torch.Stream(device="aurora") if i % 2 == 0 else au.Stream()).stream_id
            for i in range(pool_size * 4)
        }
        self.assertEqual(extra_ids, set(cycle_ids))
        stats_after_normal = au._C.stream_pool_stats()
        self.assertEqual(stats_after_normal["normal_priority_created"], pool_size)

        # Negative priorities clamp to the high-priority pool and stay strictly bounded.
        priorities = (-1, -2, -5, -100)
        high_ids = {
            torch.Stream(device="aurora", priority=priorities[i % len(priorities)]).stream_id
            for i in range(pool_size * 4)
        }
        self.assertEqual(len(high_ids), pool_size)
        self.assertNotIn(0, high_ids)
        self.assertTrue(high_ids.isdisjoint(extra_ids))
        stats_after_high = au._C.stream_pool_stats()
        self.assertEqual(stats_after_high["high_priority_created"], pool_size)
        self.assertEqual(stats_after_high["normal_priority_created"], pool_size)

        # Device validation rejects out-of-range device indices.
        with self.assertRaises(RuntimeError):
            torch.Stream(device="aurora:1")

    def test_global_pool_dispatch_via_futures(self):
        pool_size = au._C.stream_pool_stats()["pool_size"]
        default = au.default_stream()
        seen_ids: set[int] = set()

        for i in range(pool_size * 4):
            caller_stream = default if i % 2 == 0 else au.Stream()
            with au.stream(caller_stream):
                x = torch.full((32,), float(i), device="aurora")
                fut = torch.futures.Future(devices=[torch.device("aurora:0")])
                cb_streams = []

                def cb(f, record=cb_streams):
                    cur = au.current_stream()
                    record.append(cur)
                    return f.wait() * 2.0 + 1.0

                if i % 3 == 0:
                    # Callback attached after completion still runs on a global-pool stream.
                    fut.set_result(x)
                    child = fut.then(cb)
                else:
                    child = fut.then(cb)
                    fut.set_result(x)

                out = child.wait()
                self.assertEqual(au.current_stream(), caller_stream)
                self.assertEqual(len(cb_streams), 1)
                self.assertNotEqual(cb_streams[0], default)
                self.assertNotEqual(cb_streams[0].stream_id, 0)
                seen_ids.add(cb_streams[0].stream_id)
                torch.testing.assert_close(
                    out.cpu(), torch.full((32,), float(i * 2 + 1))
                )

        self.assertEqual(len(seen_ids), pool_size)
        self.assertEqual(au._C.stream_pool_stats()["normal_priority_created"], pool_size)

    def test_explicit_stream_correctness_and_allocator_reuse(self):
        pool_size = au._C.stream_pool_stats()["pool_size"]
        s1, s2 = au.Stream(), au.Stream()
        self.assertNotEqual(s1, s2)
        self.assertNotEqual(s1, au.default_stream())

        # Reconstructing an explicit stream from its stream_id preserves identity and execution.
        rebuilt = torch.Stream(
            stream_id=s1.stream_id, device_index=0, device_type=s1.device_type
        )
        self.assertEqual(rebuilt, s1)
        if _native_handle(s1) is not None:
            self.assertEqual(_native_handle(rebuilt), _native_handle(s1))

        e = au.Event()
        with au.stream(rebuilt):
            src = torch.arange(64, device="aurora", dtype=torch.float32) * 2.0
            e.record(rebuilt)
        with au.stream(s2):
            e.wait(s2)
            src.record_stream(s2)
            dst = src + 5.0
            s2.synchronize()
        self.assertTrue(s2.query())
        self.assertTrue(e.query())
        torch.testing.assert_close(dst.cpu(), torch.arange(64, dtype=torch.float32) * 2.0 + 5.0)
        del src, dst
        au.empty_cache()

        # Once all pool_size slots have a warm caching-allocator bin, repeatedly
        # requesting new au.Stream() objects must not trigger unbounded hipMalloc growth.
        for i in range(pool_size):
            s = au.Stream()
            with au.stream(s):
                x = torch.full((1024,), float(i), device="aurora")
                y = x + 1.0
                got = y.cpu()
            torch.testing.assert_close(got, torch.full((1024,), float(i + 1)))
            del x, y

        mallocs_after_warm = au.memory_stats()["hip_malloc_calls"]
        for i in range(pool_size * 2):
            s = au.Stream()
            with au.stream(s):
                x = torch.full((1024,), float(i), device="aurora")
                y = x + 1.0
                got = y.cpu()
            torch.testing.assert_close(got, torch.full((1024,), float(i + 1)))
            del x, y

        self.assertEqual(au.memory_stats()["hip_malloc_calls"], mallocs_after_warm)

    def test_capture_skips_active_pool_stream_and_preserves_replay(self):
        pool_size = au._C.stream_pool_stats()["pool_size"]
        s_cap = au.Stream()
        x = torch.full((64,), 2.0, device="aurora")
        with au.stream(s_cap):
            warm = x * 3.0 + 1.0
            s_cap.synchronize()
        del warm

        g = au.Graph()
        with au.stream(s_cap), au.graph(g):
            self.assertEqual(au._C.stream_pool_stats()["active_captures"], 1)
            if hasattr(s_cap, "is_capturing"):
                self.assertTrue(s_cap.is_capturing())
            captured = x * 3.0 + 1.0

            # Requesting > pool_size streams during capture must never collide with s_cap.
            acquired = [
                torch.Stream(device="aurora") if i % 2 == 0 else au.Stream()
                for i in range(pool_size * 2)
            ]
            self.assertTrue(all(s.stream_id != s_cap.stream_id for s in acquired))
            self.assertTrue(all(s.stream_id != 0 for s in acquired))

            # Eager work, sync, and Future global-pool callbacks on another stream remain valid.
            s_bg = acquired[0]
            with au.stream(s_bg):
                bg = torch.full((16,), 4.0, device="aurora") * 2.0
                s_bg.synchronize()
                torch.testing.assert_close(bg.cpu(), torch.full((16,), 8.0))

                fut_streams = []
                for j in range(pool_size + 4):
                    fut = torch.futures.Future(devices=[torch.device("aurora:0")])
                    child = fut.then(
                        lambda f, rec=fut_streams: (
                            rec.append(au.current_stream().stream_id),
                            f.wait() + 1.0,
                        )[1]
                    )
                    fut.set_result(torch.full((8,), float(j), device="aurora"))
                    res = child.wait()
                    torch.testing.assert_close(res.cpu(), torch.full((8,), float(j + 1)))
                self.assertNotIn(s_cap.stream_id, fut_streams)

        self.assertEqual(au._C.stream_pool_stats()["active_captures"], 0)
        if hasattr(s_cap, "is_capturing"):
            self.assertFalse(s_cap.is_capturing())

        # Once capture ends, s_cap's slot becomes reusable again and g.replay() remains valid.
        post_ids = {au.Stream().stream_id for _ in range(pool_size * 2)}
        self.assertIn(s_cap.stream_id, post_ids)

        with au.stream(s_cap):
            eager = torch.full((16,), 9.0, device="aurora") + 1.0
            s_cap.synchronize()
            torch.testing.assert_close(eager.cpu(), torch.full((16,), 10.0))
            del eager

            for val in (5.0, -3.5, 11.25):
                x.copy_(torch.full((64,), val))
                g.replay()
                torch.testing.assert_close(
                    captured.cpu(), torch.full((64,), val * 3.0 + 1.0)
                )

        del g, x, captured

    def test_capture_forked_stream_and_default_stream_capture(self):
        pool_size = au._C.stream_pool_stats()["pool_size"]
        s_cap = au.Stream()
        s_fork = au.Stream()
        self.assertNotEqual(s_cap.stream_id, s_fork.stream_id)

        buf = torch.zeros(32, device="aurora")
        with au.stream(s_cap):
            buf.add_(1.0)
            s_cap.synchronize()
            buf.zero_()
            s_cap.synchronize()

        g_fork = au.Graph()
        with au.stream(s_cap), au.graph(g_fork):
            e1, e2 = au.Event(), au.Event()
            buf.add_(1.0)
            e1.record(s_cap)
            e1.wait(s_fork)
            with au.stream(s_fork):
                buf.add_(2.5)
                e2.record(s_fork)
            # Both origin and forked streams are capturing and must be skipped.
            during = {au.Stream().stream_id for _ in range(pool_size * 2)}
            self.assertNotIn(s_cap.stream_id, during)
            self.assertNotIn(s_fork.stream_id, during)
            e2.wait(s_cap)

        self.assertEqual(au._C.stream_pool_stats()["active_captures"], 0)
        with au.stream(s_cap):
            g_fork.replay()
            g_fork.replay()
            torch.testing.assert_close(buf.cpu(), torch.full((32,), 7.0))
        del g_fork, buf

        # Default stream capture remains intact and disjoint from pooled streams.
        self.assertEqual(au.current_stream(), au.default_stream())
        dx = torch.full((32,), 2.0, device="aurora")
        _ = dx * 2.0
        au.synchronize()
        g_def = au.Graph()
        with au.graph(g_def):
            dy = dx * 2.0 + 1.0
            during_def = {au.Stream().stream_id for _ in range(pool_size * 2)}
            self.assertNotIn(0, during_def)
        for val in (3.0, 7.0):
            dx.copy_(torch.full((32,), val))
            g_def.replay()
            torch.testing.assert_close(dy.cpu(), torch.full((32,), val * 2.0 + 1.0))
        del g_def, dx, dy

    def test_capture_error_and_abandonment_release_active_count(self):
        pool_size = au._C.stream_pool_stats()["pool_size"]
        s_cap = au.Stream()
        x = torch.zeros(16, device="aurora")
        with au.stream(s_cap):
            x.add_(1.0)
            s_cap.synchronize()

        # 1) Python exception inside au.graph() still runs capture_end().
        g1 = au.Graph()
        with self.assertRaisesRegex(ValueError, "abort capture"):
            with au.stream(s_cap), au.graph(g1):
                x.add_(1.0)
                raise ValueError("abort capture")
        self.assertEqual(au._C.stream_pool_stats()["active_captures"], 0)
        del g1

        # 2) Invalidated capture stays excluded until capture_end(), then clears cleanly.
        g2 = au.Graph()
        with au.stream(s_cap):
            g2.capture_begin()
            with self.assertRaises(RuntimeError):
                s_cap.synchronize()
            during_invalidated = {au.Stream().stream_id for _ in range(pool_size * 2)}
            self.assertNotIn(s_cap.stream_id, during_invalidated)
            with self.assertRaises(RuntimeError):
                g2.capture_end()
        self.assertEqual(au._C.stream_pool_stats()["active_captures"], 0)
        del g2

        # 3) Abandoned Graph destroyed without capture_end() cleans up in ~Graph().
        g3 = au.Graph()
        with au.stream(s_cap):
            g3.capture_begin()
            self.assertEqual(au._C.stream_pool_stats()["active_captures"], 1)
        del g3
        gc.collect()
        self.assertEqual(au._C.stream_pool_stats()["active_captures"], 0)

        # 4) EndCapture itself fails for an abandoned, invalidated graph.
        # Its destructor must not leave that error for the next launch.
        with au.stream(s_cap):
            g4 = au.Graph()
            g4.capture_begin()
            with self.assertRaises(RuntimeError):
                s_cap.synchronize()
            del g4
            gc.collect()
            x.add_(1.0)
        self.assertEqual(au._C.stream_pool_stats()["active_captures"], 0)

        # s_cap is completely usable after all error/abandonment paths.
        with au.stream(s_cap):
            x.zero_()
            x.add_(4.0)
            s_cap.synchronize()
        torch.testing.assert_close(x.cpu(), torch.full((16,), 4.0))
        del x
        au.empty_cache()

    def test_concurrent_pool_access_and_capture_isolation(self):
        pool_size = au._C.stream_pool_stats()["pool_size"]
        num_threads = 8
        barrier = threading.Barrier(num_threads)
        errors: list[BaseException] = []
        normal_ids: set[int] = set()
        high_ids: set[int] = set()
        lock = threading.Lock()

        def worker(tid: int):
            try:
                # Every new thread starts on the default stream independently.
                if au.current_stream() != au.default_stream():
                    raise AssertionError("Thread did not start on default stream")
                local_normal: set[int] = set()
                local_high: set[int] = set()
                barrier.wait()
                for i in range(pool_size):
                    s = torch.Stream(device="aurora")
                    h = au.Stream(priority=-1)
                    local_normal.add(s.stream_id)
                    local_high.add(h.stream_id)
                    with au.stream(s):
                        if au.current_stream() != s:
                            raise AssertionError("Thread-local current_stream mismatch")
                        t = torch.full((64,), float(tid * 100 + i), device="aurora")
                        y = t * 2.0 + 1.0
                        s.synchronize()
                        torch.testing.assert_close(
                            y.cpu(), torch.full((64,), float((tid * 100 + i) * 2 + 1))
                        )
                    fut = torch.futures.Future(devices=[torch.device("aurora:0")])
                    seen = []
                    child = fut.then(
                        lambda f, rec=seen: (
                            rec.append(au.current_stream().stream_id),
                            f.wait() + 3.0,
                        )[1]
                    )
                    fut.set_result(torch.full((16,), float(i), device="aurora"))
                    res = child.wait()
                    local_normal.add(seen[0])
                    torch.testing.assert_close(res.cpu(), torch.full((16,), float(i + 3)))
                with lock:
                    normal_ids.update(local_normal)
                    high_ids.update(local_high)
            except BaseException as exc:  # pragma: no cover - surfaced below
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        if errors:
            raise errors[0]

        self.assertEqual(au.current_stream(), au.default_stream())
        self.assertNotIn(0, normal_ids)
        self.assertNotIn(0, high_ids)
        self.assertTrue(normal_ids.isdisjoint(high_ids))
        self.assertLessEqual(len(normal_ids), pool_size)
        self.assertLessEqual(len(high_ids), pool_size)
        stats = au._C.stream_pool_stats()
        self.assertLessEqual(stats["normal_priority_created"], pool_size)
        self.assertLessEqual(stats["high_priority_created"], pool_size)

        # Concurrent threads acquiring streams while main thread captures on s_cap.
        s_cap = au.Stream()
        x_cap = torch.full((32,), 3.0, device="aurora")
        with au.stream(s_cap):
            _ = x_cap * 4.0
            s_cap.synchronize()

        cap_errors: list[BaseException] = []
        cap_seen: set[int] = set()
        cap_threads_n = 4
        cap_barrier = threading.Barrier(cap_threads_n)

        def capture_contender():
            try:
                local: set[int] = set()
                cap_barrier.wait()
                for j in range(pool_size * 2):
                    s = torch.Stream(device="aurora")
                    local.add(s.stream_id)
                    if j % 8 == 0:
                        fut = torch.futures.Future(devices=[torch.device("aurora:0")])
                        rec = []
                        child = fut.then(
                            lambda f, r=rec: (
                                r.append(au.current_stream().stream_id),
                                f.wait() + 1.0,
                            )[1]
                        )
                        fut.set_result(torch.full((8,), float(j), device="aurora"))
                        out = child.wait()
                        local.add(rec[0])
                        torch.testing.assert_close(out.cpu(), torch.full((8,), float(j + 1)))
                with lock:
                    cap_seen.update(local)
            except BaseException as exc:  # pragma: no cover - surfaced below
                with lock:
                    cap_errors.append(exc)

        g = au.Graph()
        with au.stream(s_cap), au.graph(g):
            out_cap = x_cap * 4.0 + 2.0
            contenders = [threading.Thread(target=capture_contender) for _ in range(cap_threads_n)]
            for t in contenders:
                t.start()
            for t in contenders:
                t.join()

        if cap_errors:
            raise cap_errors[0]
        self.assertNotIn(s_cap.stream_id, cap_seen)
        self.assertEqual(au._C.stream_pool_stats()["active_captures"], 0)

        with au.stream(s_cap):
            x_cap.copy_(torch.full((32,), 5.0))
            g.replay()
            torch.testing.assert_close(out_cap.cpu(), torch.full((32,), 22.0))

        del g, x_cap, out_cap
        au.empty_cache()


if __name__ == "__main__":
    unittest.main(verbosity=2)
