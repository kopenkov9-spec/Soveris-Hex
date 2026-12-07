"""One CUDA context for neural evolution and inference, CPU workers for physics."""
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import traceback
import numpy as np
import decision_head


class CudaRuntime:
    def __init__(self):
        os.environ.setdefault('CUPY_CACHE_DIR',str(Path(__file__).resolve().parent/'.cuda_cache'))
        try:
            import cupy as cp
            cp.cuda.Device(0).use()
            cp.get_default_memory_pool().set_limit(size=512*1024*1024)
            # Fail before training starts if DLLs, compiler or driver are missing.
            cp.tanh(cp.ones((1,4),dtype=cp.float32)@cp.ones((4,1),dtype=cp.float32)).get()
        except Exception as exc:
            raise RuntimeError('CUDA unavailable. Run 07_install_cuda.bat or select cpu. '+str(exc)) from exc
        self.xp=cp; self.source=None; self.weights=None
        props=cp.cuda.runtime.getDeviceProperties(0)
        self.name=props['name'].decode() if isinstance(props['name'],bytes) else props['name']

    def policy(self,obs,weights,full=False,*,navigation=False):
        import hexapod as h
        cp=self.xp
        if weights is not self.source:
            self.source=weights; self.weights=cp.asarray(weights,dtype=cp.float32)
        w=self.weights
        if navigation and full:
            inputs=cp.asarray(np.concatenate((obs,decision_head.features(obs))),dtype=cp.float32)
            x=inputs[:h.OBS]
        else:x=cp.asarray(obs,dtype=cp.float32)
        z=cp.tanh(x@w[:h.B1].reshape(h.OBS,h.HIDDEN)+w[h.B1:h.SKIP])
        deep=cp.tanh(z@w[h.W2:h.B2].reshape(h.HIDDEN,h.DEEP)+w[h.B2:h.HEAD])
        skip=w[h.SKIP:h.W2].reshape(h.HIDDEN,h.OUT); head=w[h.HEAD:h.BIAS].reshape(h.DEEP,h.OUT)
        if navigation and full:
            out=decision_head.commands(cp,z,deep,skip,head,w[h.BIAS:],inputs[h.OBS:])
            return cp.asnumpy(out)
        out=cp.tanh(z@skip+deep@head+w[h.BIAS:])
        return cp.asnumpy(out if full else out[:h.ACT])


class SerialPool:
    """Executor interface without extra processes, CUDA contexts or world caches."""
    def __enter__(self):return self
    def __exit__(self,*args):
        import hexapod as h
        h.clear_world_cache()
    def map(self,fn,jobs,chunksize=1):return map(fn,jobs)


class _RemotePolicy:
    """Each worker sends observations to the trainer, which owns the GPU."""
    def __init__(self, pipe, primary):
        self.pipe = pipe
        self.primary = primary
        self.auxiliary = None

    def policy(self, obs, weights, full=False, *, navigation=False):
        auxiliary = weights is not self.primary
        if auxiliary and weights is not self.auxiliary:
            # Legacy adventure can switch to its separate righting policy.
            self.pipe.send(('auxiliary', weights))
            self.auxiliary = weights
        self.pipe.send(('infer', obs, full, navigation, auxiliary))
        return self.pipe.recv()


def _physics_worker(pipe,remote=True):
    import hexapod as h
    from ppo import CourseWorker
    course=CourseWorker()
    try:
        while (message := pipe.recv()) is not None:
            evaluator, job = message
            h._cuda_runtime = _RemotePolicy(pipe, job[0]) if remote else None
            if evaluator=='course':
                result=course(job)
            else:
                result = h.evaluate_candidate(job) if evaluator=='evaluate_candidate' else h.evaluate(job)
            pipe.send(('result', result))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        pipe.send(('error', traceback.format_exc()))
    finally:
        h._cuda_runtime = None
        course.close()
        h.clear_world_cache()
        pipe.close()


class CudaPhysicsPool:
    def __init__(self, runtime, count):
        self.runtime = runtime
        self.count = count
        self.workers = {}
        self.active = {}

    def __enter__(self):
        ctx = mp.get_context('spawn')
        try:
            for _ in range(self.count):
                parent, child = ctx.Pipe()
                proc = ctx.Process(target=_physics_worker, args=(child,self.runtime is not None), daemon=True)
                try:
                    proc.start()
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
                self.workers[parent] = proc
        except BaseException:
            self.__exit__(True, None, None)
            raise
        return self

    def __exit__(self, exc_type, *_):
        for pipe, proc in self.workers.items():
            if proc.is_alive():
                if exc_type or self.active:
                    proc.terminate()
                else:
                    try:pipe.send(None)
                    except (BrokenPipeError, EOFError, OSError):pass
        for pipe, proc in self.workers.items():
            proc.join(2)
            if proc.is_alive():
                proc.terminate()
                proc.join()
            pipe.close()
            proc.close()
        self.workers.clear()
        self.active.clear()

    def map(self, fn, jobs, chunksize=1):
        import hexapod as h
        from ppo import CourseWorker
        course=isinstance(fn,CourseWorker)
        if course and len(jobs)!=self.count:raise ValueError('One navigation stream per worker required')
        if not course and fn not in (h.evaluate, h.evaluate_candidate):
            raise ValueError('Expected an episode or candidate evaluator')
        pending = enumerate(jobs)
        finished = {}
        next_result = 0

        def dispatch(pipe):
            item = next(pending, None)
            if item is None:return
            index, job = item
            weights = job[0]
            self.active[pipe] = (index, weights, None)
            cpu_weights=self.runtime.xp.asnumpy(weights) if self.runtime and weights is not None else weights
            pipe.send(('course' if course else fn.__name__, (cpu_weights, *job[1:])))

        for pipe in self.workers:dispatch(pipe)
        while self.active:
            for pipe in wait(list(self.active)):
                index, weights, auxiliary = self.active[pipe]
                msg = pipe.recv()
                if msg[0] == 'infer':
                    _, obs, full, navigation, use_auxiliary = msg
                    out = self.runtime.policy(obs, auxiliary if use_auxiliary else weights, full, navigation=navigation)
                    pipe.send(out)
                elif msg[0] == 'auxiliary':
                    self.active[pipe] = (index, weights, self.runtime.xp.asarray(msg[1]))
                elif msg[0] == 'error':
                    raise RuntimeError('Physics worker failed\n' + msg[1])
                else:
                    finished[index] = msg[1]
                    del self.active[pipe]
                    dispatch(pipe)
                    # Evolution ranks candidates in the input order.
                    while next_result in finished:
                        yield finished.pop(next_result)
                        next_result += 1
