# Which Python threads are at rest: their innermost Python frame stands at a call that waits in C with the GIL let go, runs nothing of the
# program's meanwhile, and needs the GIL to go on. A thread that is at one of them stays there for as long as another one keeps the GIL.
# threads_at_rest.h looks at the threads, with what question() gives; here is where they may stand. A place that is not known is not at rest:
# learn(), called once such a look is over, finds out about it for the next one, so that no look compiles or studies anything
import _signal
import _thread
import functools
import sys
import threading
import time
import types
import zlib

# The newest Python whose standard library these places were tested with
_NEWEST = (3, 15)
# (module, function, what it calls there), of the standard library. With fingerprints as below where the function calls what it was given
_PLACES = (
    ('threading', 'Condition.wait', 'waiter.acquire'),
    ('threading', 'Thread._wait_for_tstate_lock', 'lock.acquire'),
    ('threading', 'Thread.join', 'self._handle.join'),
    ('threading', 'Thread.join', 'self._os_thread_handle.join'),
    ('concurrent.futures.thread', '_worker', 'work_queue.get'),
    ('selectors', 'SelectSelector.select', 'self._select'),
    ('selectors', 'PollSelector.select', 'self._selector.poll'),
    ('selectors', '_PollLikeSelector.select', 'self._selector.poll'),
    ('selectors', 'EpollSelector.select', 'self._selector.poll'),
    ('socket', 'socket.accept', 'self._accept'),
    ('socket', 'SocketIO.readinto', 'self._sock.recv_into'),
    ('multiprocessing.connection', 'Connection._recv', 'read'),
    ('multiprocessing.synchronize', 'Condition.wait', 'self._wait_semaphore.acquire'),
    ('multiprocessing.synchronize', 'Condition.wait', 'self._lock.acquire'),
    ('multiprocessing.synchronize', 'SemLock.__enter__', 'self._semlock.__enter__'),
    ('multiprocessing.popen_fork', 'Popen.poll', 'os.waitpid'),
    ('subprocess', 'Popen._try_wait', 'os.waitpid'),
    ('multiprocessing.pool', 'Pool._handle_tasks', 'iter taskqueue.get', (4095426214,)),
    ('multiprocessing.pool', 'Pool._handle_results', 'get', (1431889734,)),
    ('multiprocessing.pool', 'worker', 'get', (2104377645,)),
    ('multiprocessing.queues', 'Queue.get', 'self._rlock.acquire', (1869504861,)),
    # (short calls of the system, without the GIL)
    ('multiprocessing.connection', 'Connection._send', 'write'),
    ('multiprocessing.connection', 'SocketClient', 's.connect'),
    ('multiprocessing.connection', 'SocketClient', 's.setblocking'),
    ('multiprocessing.reduction', 'recvfds', 'sock.recvmsg'),
    ('socket', 'socket.__init__', '_socket.socket.__init__'),
    ('socket', 'socket._real_close', '_ss.close'),
)
# Of libraries: with the fingerprints of the function in the versions that were read and tested. Only where it is one of these, and the library's
# major version one of those in _MAJORS: what the call does in C cannot be seen
# Never PyTorch's backward, though it lets the GIL go: threads of its own allocate GPU memory meanwhile, without the GIL, and could be refused what is lent
_LIBRARY_PLACES = (
    ('zmq.sugar', 'device', 'proxy', (4131181269,)),
    ('zmq.sugar.poll', 'Poller.poll', 'zmq_poll', (1042776742,)),
    ('zmq.utils.garbage', 'GarbageCollectorThread.run', 's.recv', (4040699930,)),
    # (where zmq.device is a function in C, before pyzmq 26.3)
    ('ipykernel.heartbeat', 'Heartbeat.run', 'zmq.device', (936655349, 41773865)),
    ('ipykernel.parentpoller', 'ParentPollerUnix.run', 'time.sleep', (62375914, 3553620632)),
    ('ipykernel.iostream', 'OutStream._watch_pipe_fd', 'os.read', (2608459956, 477825002)),
    ('_pydevd_bundle.pydevd_comm', 'ReaderThread._read_line', 'self.sock.recv', (4208971679,)),
    ('_pydevd_bundle.pydevd_comm', 'ReaderThread._read', 'self.sock.recv', (2726562829,)),
    ('tornado.iostream', 'IOStream.write_to_fd', 'self.socket.send', (2764010288,)),
    ('lightning.pytorch.callbacks.progress.rich_progress', '_RefreshThread.run', 'time.sleep', (2642710534,)),
    ('pytorch_lightning.callbacks.progress.rich_progress', '_RefreshThread.run', 'time.sleep', (2642710534,)),
    ('wandb.sdk.lib.service.service_finalizer', 'ServiceFinalizer._publish_queue', 'self._queue.get', (2627364633,)),
    ('wandb.sdk.lib.sock_client', 'SockClient._read_packet_bytes', 'self._sock.recv', (1964116663, 1909679270)),
    ('distributed.profile', '_watch', 'sleep', (3500699184,)),
    ('ray._private.worker', 'Worker.print_logs', 'subscriber.poll', (476531936,)),
    ('ray._private.worker', 'listen_error_messages', 'worker.gcs_error_subscriber.poll', (504016267, 2987102147)),
    ('ray._private.worker', 'wait', 'worker.core_worker.wait', (2045469950,)),
    ('ray.train.v2._internal.execution.worker_group.thread_runner', 'ThreadRunner._monitor_target', 'self._exc_queue.get', (2419990292,)),
)
# {a module's first name: (the module that says the version, where, the major versions)}
_MAJORS = {'zmq': ('zmq', '__version__', (25, 26, 27)), 'ipykernel': ('ipykernel', '__version__', (6, 7)), '_pydevd_bundle': ('debugpy', '__version__', (1,)),
           'tornado': ('tornado', 'version', (6,)), 'lightning': ('lightning', '__version__', (2,)), 'pytorch_lightning': ('pytorch_lightning', '__version__', (2,)),
           'wandb': ('wandb', '__version__', (0,)), 'distributed': ('distributed', '__version__', (2024, 2026)), 'ray': ('ray', '__version__', (2,))}
# (time.sleep, which the program's own functions may call anywhere: not what something has put in its place)
_SLEEP = time.sleep if type(time.sleep) is type(len) and time.sleep.__self__ is time else None
_OPTIMIZED = 1
# {id(code): (code, {f_lasti: (bytes, guard)})}, as threads_at_rest.h's waits reads it: see calls. (By identity: two functions of the same text have equal codes)
table = {}
_studied, _sleepers = set(), []


def specialized(name):
    # The instruction name and what the interpreter makes of it as it runs, as bytes, or None where it changes none (before Python 3.12). Any other byte is a
    # tool's or a trace function's
    if sys.version_info < (3, 12):
        return None
    numbers = sys.modules['dis']._all_opmap
    return bytes({numbers[n] for n in (name, *getattr(sys.modules['opcode'], '_specializations', {}).get(name, ())) if n in numbers})


def _loaded_by(ins, i):
    # What instruction i loads, as it is written ('self._queue.get'), and the instruction that loads its first name
    names = [ins[i].argval[-1] if isinstance(ins[i].argval, tuple) else ins[i].argval]
    while ins[i].opname in ('LOAD_ATTR', 'LOAD_METHOD'):
        # (behind a jump another object may be there)
        if ins[i].is_jump_target:
            return None, None
        i -= 1
        while i > 0 and ins[i].opname in ('CACHE', 'PUSH_NULL'):
            i -= 1
        if i < 0 or 'LOAD' not in ins[i].opname or ins[i].opname == 'LOAD_CONST':
            return None, None
        names.append(ins[i].argval[-1] if isinstance(ins[i].argval, tuple) else ins[i].argval)
    return '.'.join(map(str, reversed(names))), ins[i]


def calls(code, chain):
    # Where code calls chain: {f_lasti: (specialized's, guard)}. guard, of time.sleep: (global name, what it must be, its attribute or None, what that must be),
    # as only the module's own function is known; else None. 'iter ' before chain: a loop over iter(chain, None), where the thread stands at the loop's own instruction
    import dis
    loop, chain = chain.startswith('iter '), chain.split(' ')[-1]
    places, last = {}, chain.split('.')[-1]
    ins = list(dis.get_instructions(code))
    # (3.11: the PRECALL takes the arguments off, and the CALL behind it the function. A thread stands at either, as the call was specialized or not)
    made = ('PRECALL', 'CALL_FUNCTION_EX') if 'PRECALL' in dis.opmap else ('CALL', 'CALL_KW', 'CALL_FUNCTION', 'CALL_FUNCTION_KW', 'CALL_METHOD', 'CALL_FUNCTION_EX')
    for i, x in enumerate(ins):
        if 'LOAD' not in x.opname or x.opname == 'LOAD_CONST' or not (x.argval == last or isinstance(x.argval, tuple) and x.argval[-1] == last):
            continue
        written, first = _loaded_by(ins, i)
        if written != chain:
            continue
        if loop:
            k = i + [y.opname for y in ins[i:]].index('FOR_ITER')
            places[ins[k].offset] = specialized('FOR_ITER'), None
            if sys.version_info < (3, 10) and ins[k-1].opname == 'EXTENDED_ARG':
                # (Python 3.9 says that it stands at this one)
                places[ins[k-1].offset] = None, None
            continue
        guard = None
        if last == 'sleep':
            if first.opname not in ('LOAD_GLOBAL', 'LOAD_NAME'):
                continue
            guard = ('sleep', _SLEEP, None, None) if chain == 'sleep' else ('time', time, 'sleep', _SLEEP)
        # (the call that takes it off the stack, with just what was put above it as arguments. A call among the arguments is another function's, and behind
        # a jump what is on the stack is not known: no place then. The jumps are a second guard: the count of what is on the stack leaves such a call out too)
        depth, start = 0, i + 1
        while ins[start].opname in ('CACHE', 'PUSH_NULL') and not ins[start].is_jump_target:
            start += 1
        for k, y in enumerate(ins[start:], start):
            if depth < 0 or y.is_jump_target or y.opcode in dis.hasjrel or y.opcode in dis.hasjabs or y.opname.startswith(('RETURN', 'RAISE', 'RERAISE')):
                break
            # (_KW: the arguments' names are above them; _EX: a tuple, and a dict or, always since Python 3.14, what stands for none)
            if y.opname in made and depth == (y.arg + y.opname.endswith('_KW') if not y.opname.endswith('_EX') else 2 if sys.version_info >= (3, 14) else 1 + (y.arg & 1)):
                # (the first CALL behind it: the next one takes this call's result)
                for z in [y] + [z for z in ins[k:k + 5] if y.opname == 'PRECALL' and z.opname == 'CALL'][:1]:
                    places[z.offset] = specialized(z.opname), guard
                break
            # (it is there until then: nothing else takes it, as a decorated function's defaults or an attribute of it, whose call would seem to be its own)
            effect = dis.stack_effect(y.opcode, y.arg if y.opcode >= dis.HAVE_ARGUMENT else None, jump=False)
            if depth == 0 and not (effect > 0 and y.opname.startswith(('LOAD', 'BUILD', 'PUSH_NULL')) and y.opname not in ('LOAD_ATTR', 'LOAD_METHOD', 'LOAD_SUPER_ATTR') or
                                   y.opname in ('CACHE', 'EXTENDED_ARG', 'KW_NAMES', 'NOP')) or depth + effect == 0 < depth:
                break
            depth += effect
    return places


def fingerprint(code, chain):
    # Of a library's function: the names that it uses, its arguments, and the call
    return zlib.crc32(repr((sorted(set(code.co_names)), code.co_varnames[:code.co_argcount + code.co_kwonlyargcount], chain)).encode())


def function_of(module, name):
    # The Python function of that name, behind its decorators; None: there is none, or it is not the module's own
    f = functools.reduce(lambda o, part: getattr(o, part, None), name.split('.'), sys.modules.get(module))
    while hasattr(f, '__wrapped__'):
        f = f.__wrapped__
    return f if getattr(f, '__module__', None) == module and hasattr(f, '__code__') else None


def _tested(module, code, chain, fingerprints):
    for package in () if module.startswith('multiprocessing.') else ('ipykernel', 'zmq') if module == 'ipykernel.heartbeat' else (module.split('.')[0],):
        where, name, majors = _MAJORS[package]
        major = str(getattr(sys.modules.get(where), name, '')).split('.')[0]
        if not (major.isdigit() and int(major) in majors):
            return False
    return fingerprint(code, chain) in fingerprints


def learn(codes):
    # After a look that found a thread at no known place: into table, the places of the modules loaded since, once for each module, and where the functions
    # in codes, those that it did not know, call time.sleep
    for module in {p[0] for p in (*_PLACES, *_LIBRARY_PLACES)} - _studied:
        if module not in sys.modules or getattr(getattr(sys.modules[module], '__spec__', None), '_initializing', False):
            continue
        _studied.add(module)
        for place in (*_PLACES, *_LIBRARY_PLACES):
            f = function_of(module, place[1]) if place[0] == module else None
            if f is not None and (len(place) < 4 or _tested(module, f.__code__, *place[2:])) and (place in _LIBRARY_PLACES or sys.version_info[:2] <= _NEWEST):
                found = calls(f.__code__, place[2])
                if found:
                    table[id(f.__code__)] = f.__code__, {**table.get(id(f.__code__), (None, {}))[1], **found}
    for c in codes:
        if _SLEEP is not None and 'sleep' in c.co_names and id(c) not in table:
            if len(_sleepers) > 200:
                # (cells of a notebook, run again and again)
                table.pop(_sleepers.pop(0), None)
            table[id(c)] = c, {**calls(c, 'sleep'), **calls(c, 'time.sleep')}
            _sleepers.append(id(c))


def _handlers():
    # The program's signal handlers, of all signals from 1 on; None: one is no function of Python's, which would show as a frame while it runs. (By their classes
    # alone: to ask an object of the program's for an attribute can run its code)
    got = tuple([_signal.getsignal(i) for i in range(1, _signal.NSIG)])
    function = types.FunctionType
    for h in got:
        while type(h) is functools.partial:
            h = h.func
        if not (h is None or issubclass(type(h), int) or h is _signal.default_int_handler or type(h) is function or type(h) is types.MethodType and type(h.__func__) is function or
                type(next((c.__dict__['__call__'] for c in type(h).__mro__ if '__call__' in c.__dict__), None)) is function):
            return None
    return got


def question(caller, gone=0):
    # What threads_at_rest.h's look asks for; None: that is not known, as with a signal handler made in C, which would work inside the main thread's waiting call. caller: the thread that waits for the
    # one that looks, and is not to be seen; gone: how many threads Python counts that a fork left behind
    # (one that calls from the main thread is where they would run, and runs nothing of Python's before it has the answer)
    main = threading.main_thread().ident
    handlers = () if caller == main else _handlers()
    if handlers is None or threading._allocate_lock is not _thread.allocate_lock:
        # (or locks of another kind, as gevent's, are what threading's functions wait for)
        return None
    # (Python counts the calling thread too, unless it is the main one, or one that Python did not start)
    counted = caller != main and type(threading._active.get(caller)) not in (type(None), threading._DummyThread)
    return (table, [], sys._current_frames, _thread._count, gone + counted, main, threading.Thread._bootstrap.__code__,
            getattr(getattr(sys, 'monitoring', None), 'get_tool', None), _signal.getsignal, handlers)
