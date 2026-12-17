"""CEA in several processes at once: each needs its own RocketCEA working folder (cea_si.py)."""
import multiprocessing as mp
from pathlib import Path

from h2cea import cea_si


def _points(start, out):
    start.wait()
    r = [cea_si.point(10 + 0.2 * i, 2.0 + 0.03 * i, 3.0).cstar for i in range(40)]
    out.put((str(cea_si._DATA_DIR), r))


def test_parallel_processes_do_not_disturb_each_other():
    """With one shared folder the Fortran runtime ends most of these processes (exit code 2)."""
    ctx = mp.get_context("spawn")
    start, out = ctx.Barrier(4), ctx.Queue()
    ps = [ctx.Process(target=_points, args=(start, out), daemon=True) for _ in range(4)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(120)
    assert [p.exitcode for p in ps] == [0] * 4
    got = [out.get(timeout=10) for _ in ps]
    assert len({d for d, _ in got} | {str(cea_si._DATA_DIR)}) == 5
    assert all(r == got[0][1] for _, r in got)


def test_data_dir_is_reused_after_release_and_cleared(tmp_path):
    a, lock_a = cea_si._private_data_dir(tmp_path)
    b, lock_b = cea_si._private_data_dir(tmp_path)
    assert (a.name, b.name) == ("h2cea_0", "h2cea_1")
    (a / "thermo.lib").write_bytes(b"incomplete copy")
    lock_a.close()
    c, lock_c = cea_si._private_data_dir(tmp_path)
    assert c == a and [f.name for f in Path(c).iterdir()] == ["lock"]
    lock_b.close()
    lock_c.close()
