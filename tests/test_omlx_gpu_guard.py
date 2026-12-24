"""oMLX and the GPU lock: the engine pool refusing loads while a job runs, and an unload waiting until the model
is gone."""
import asyncio
import types

import pytest

from metalscope import gpulock
from metalscope.omlx import patches as omlx_patches, admin as omlx_admin
from metalscope.learn import state


# ---------------------------------------------------------------- the engine pool refuses loads

class _Unavailable(Exception):
    def __init__(self, model_id, message=None):
        super().__init__(message or model_id)


def _fake_pool():
    """oMLX's EnginePool, its shape where the guard matters (0.7.3's signatures): get_engine hands back a loaded
    engine, but for a runtime-settings variant or force_lm it unloads that engine first, then evicts others by LRU
    to make room, and only then loads."""
    class Entry:
        def __init__(self, engine, resident=0):
            self.engine, self.resident, self.estimated_size = engine, resident, 107 * gpulock.GB

    class EnginePool:
        _settings_manager = None
        evict = ()                                   # the LRU victims the next load needs gone

        def __init__(self):
            self._entries = {"big": Entry(None), "loaded": Entry("engine"), "other": Entry("engine")}
            self.loads, self.unloads = [], []

        def get_entry(self, model_id):
            return self._entries.get(model_id)

        def _entry_runtime_resident_size(self, entry, runtime_settings, *, base_size=None,
                                         include_ane_reservation=True, log_decision=True):
            return entry.resident

        async def _unload_engine(self, model_id, *, local_only=False):
            self.unloads.append(model_id)
            self._entries[model_id].engine = None

        async def _load_engine(self, model_id, force_lm=False, runtime_settings=None):
            self.loads.append(model_id)
            self._entries[model_id].engine = "engine"

        async def get_engine(self, model_id, force_lm=False, _lease=False, runtime_settings=None):
            entry = self._entries[model_id]
            if entry.engine is not None and not force_lm and runtime_settings is None:
                return entry.engine
            if entry.engine is not None:
                await self._unload_engine(model_id)
            for victim in self.evict:
                await self._unload_engine(victim)
            await self._load_engine(model_id, force_lm=force_lm, runtime_settings=runtime_settings)
            return entry.engine

    omlx_patches.patch_engine_pool(types.SimpleNamespace(EnginePool=EnginePool, ModelUnavailableError=_Unavailable))
    return EnginePool()


def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


def test_engine_pool_refuses_loads_while_locked(tmp_path, monkeypatch):
    monkeypatch.setattr(gpulock, "lock_path", lambda: tmp_path / "gpu.lock")
    pool = _fake_pool()
    assert _run(pool.get_engine("big")) == "engine" and pool.loads == ["big"]
    _run(pool._unload_engine("big"))
    lock = gpulock.GpuLock(gpulock.Holder("learning toasty", stage="presence")).acquire()
    try:
        with pytest.raises(_Unavailable, match="cannot load now: learning toasty: presence"):
            _run(pool.get_engine("big"))
        with pytest.raises(_Unavailable):
            _run(pool._load_engine("big"))           # the admin route and the startup preload call this directly
        assert _run(pool.get_engine("loaded")) == "engine"    # chat with a loaded model is not touched
        _run(pool._unload_engine("big"))             # nor an unload that is not for a load (the job's own, the admin's)
    finally:
        lock.release()
    assert _run(pool.get_engine("big")) == "engine" and pool.loads == ["big", "big"]
    assert omlx_patches.GPU_LOCK_ENFORCED


def test_engine_pool_refuses_loads_while_a_job_runs_on_the_other_backend(tmp_path, monkeypatch):
    """A job on ds4 (a calibration holds no GPU lock) refuses every oMLX load: it would sit beside ds4's model. A job
    on one of oMLX's own models refuses nothing: its requests load its model, a learn job reloads it."""
    monkeypatch.setattr(gpulock, "lock_path", lambda: tmp_path / "gpu.lock")
    pool = _fake_pool()
    pool.evict = ("other",)
    running = [dict(job="c-1", kind="calibrate", name="pirate", model="V41-ds4")]
    monkeypatch.setattr(state, "running", lambda exclude=None: running[0])
    with pytest.raises(_Unavailable, match=r"^Model 'big' cannot load now: a job is running: calibrating pirate \(metalscope jobs\); "
                                           "models load again when it is done$"):
        _run(pool.get_engine("big"))
    with pytest.raises(_Unavailable):
        _run(pool._load_engine("big"))               # the admin route
    assert pool.loads == [] and pool.unloads == []   # nothing evicted for it either
    running[0] = dict(job="c-2", kind="calibrate", name="pirate", model="big")       # a job on oMLX's own model
    assert _run(pool.get_engine("big")) == "engine" and pool.loads == ["big"]
    for typed in ("loaded", "mlx-community/loaded"):         # from the terminal the job keeps the name as typed
        running[0] = dict(job="l-1", kind="learn", name="pirate", model=typed)
        _run(pool._unload_engine("other"))
        assert _run(pool.get_engine("other")) == "engine"      # its writer, another of oMLX's models


def test_a_locked_gpu_never_leaves_a_loaded_model_unloaded(tmp_path, monkeypatch):
    """oMLX unloads the served engine for a runtime-settings variant or force_lm, and evicts others, before it gets
    to _load_engine: refused only there, the lock left the served model unloaded."""
    monkeypatch.setattr(gpulock, "lock_path", lambda: tmp_path / "gpu.lock")
    pool = _fake_pool()
    pool.evict = ("other",)
    lock = gpulock.GpuLock(gpulock.Holder("learning toasty")).acquire()
    try:
        for call in (dict(runtime_settings=object()), dict(force_lm=True)):
            with pytest.raises(_Unavailable, match="'loaded' cannot load now: learning toasty"):
                _run(pool.get_engine("loaded", **call))
        with pytest.raises(_Unavailable, match="'big' cannot load now"):
            _run(pool.get_engine("big"))             # nor is another model evicted for a load that will be refused
        assert pool.unloads == [] and pool.loads == []
        assert pool._entries["loaded"].engine == pool._entries["other"].engine == "engine"
    finally:
        lock.release()
    assert _run(pool.get_engine("loaded", force_lm=True)) == "engine"
    assert pool.unloads == ["loaded", "other"] and pool.loads == ["loaded"]


def test_engine_pool_waits_for_memory_after_a_killed_run(tmp_path, monkeypatch):
    """Against what oMLX admits the load by (its resident size: 70 GB with expert offload), not the files' 107 GB;
    vm_stat is read off the event loop; and only the load waits: an eviction for it goes ahead (it frees memory)."""
    import threading
    monkeypatch.setattr(gpulock, "lock_path", lambda: tmp_path / "gpu.lock")
    pool = _fake_pool()
    pool._entries["big"].resident = 70 * gpulock.GB
    gpulock.GpuLock(gpulock.Holder("learning toasty")).acquire().release(clean=False)   # as if killed
    free, threads = [30 * gpulock.GB], []

    def available():
        threads.append(threading.current_thread())
        return free[0]
    monkeypatch.setattr(gpulock, "available", available)
    pool.evict = ("other",)
    with pytest.raises(_Unavailable, match="stopped without releasing it, and only 30 GB is free"):
        _run(pool.get_engine("big"))
    assert pool.unloads == ["other"] and pool.loads == []
    free[0] = 80 * gpulock.GB
    assert _run(pool.get_engine("big")) == "engine"
    assert threads and threading.main_thread() not in threads


# ---------------------------------------------------------------- unload waits until the model is gone

class _SlowAdmin:
    """oMLX answering 202 while requests are in flight: still loaded for two polls."""
    def __init__(self):
        self.polls = 0

    def unload(self, model_id):
        return {"status": "unloading", "message": f"Aborting active requests before unloading {model_id}"}

    def admin_models(self):
        self.polls += 1
        return [{"id": "m", "loaded": self.polls < 3, "is_loading": False}]


def test_unload_waits_for_a_202(monkeypatch):
    monkeypatch.setattr(gpulock.time, "sleep", lambda s: None)
    admin, out = _SlowAdmin(), []
    omlx_admin.unload(admin, "m", log=out.append)
    assert admin.polls == 3
    assert out == ["Aborting active requests before unloading m", "unloaded m"]


def test_unload_gives_up(monkeypatch):
    monkeypatch.setattr(gpulock.time, "sleep", lambda s: None)
    admin = _SlowAdmin()
    admin.admin_models = lambda: [{"id": "m", "loaded": True}]
    with pytest.raises(omlx_admin.ServerError, match="did not unload"):
        omlx_admin.unload(admin, "m", log=lambda s: None, timeout=0)
