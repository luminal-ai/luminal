"""The reference runtime releases the interpreter while a plan computes."""

import torch
from backend_test_utils import keeping_code
from luminal_torch_reference_compiler import Compiler


def test_other_python_threads_run_while_a_plan_computes():
    """The reference runtime releases the interpreter while a plan computes,
    as torch releases it around its own kernels. A second thread counts
    while one call runs; with the interpreter held for the whole call it
    could not count at all."""
    import threading
    import time

    def program(x, w):
        return torch.relu(x @ w) @ w.t()

    torch.manual_seed(0)
    x, w = torch.randn(128, 128), torch.randn(128, 128)
    compiler = keeping_code(Compiler)()
    with torch.no_grad():
        torch.compile(program, backend=compiler, fullgraph=True)(x, w)
    (code,) = compiler.code_objects

    ticks = [0]
    stop = threading.Event()

    def tick():
        while not stop.is_set():
            ticks[0] += 1
            time.sleep(0.001)

    ticker = threading.Thread(target=tick)
    ticker.start()
    try:
        time.sleep(0.05)
        before = ticks[0]
        began = time.perf_counter()
        (out,) = code([x, w])
        spent = time.perf_counter() - began
        during = ticks[0] - before
    finally:
        stop.set()
        ticker.join()

    torch.testing.assert_close(out, program(x, w), atol=1e-3, rtol=1e-3)
    assert spent > 0.05, f"the call took {spent:.3f}s, too short to observe"
    # One tick a millisecond when the interpreter is free; none when held.
    assert during >= 10, f"another thread ran {during} times during a {spent:.3f}s call"
