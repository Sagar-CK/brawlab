"""Opt-in single-tick observation packing for the eight Boat policy processes."""
import ctypes
from pathlib import Path

import numpy as np

STATUS = ("air_jumps", "stun_amount", "dodge_wait", "dodge_invuln_ms", "respawn_invuln_ms",
          "power_frame", "airborne", "in_move", "dodging", "facing_left", "recovery_used",
          "wall", "stun_state", "held_kind", "held_slot", "move_id", "power_id")
FIELDS = [
    ("ff", "f2", (2, 13)), ("fc", "u1", (2, 10)), ("mask", "i2", (2,)),
    ("move", "i2", (2,)), ("power", "i2", (2,)), ("itf", "f2", (8, 7)),
    ("itc", "u1", (8, 8)), ("pwf", "f2", (2, 4, 5)), ("pwc", "u1", (2, 4, 3)),
    ("pwid", "i2", (2, 4)), ("plf", "f2", (10, 2)), ("plc", "u1", (10, 3)),
    ("wf", "f2", (7,)), ("wc", "u1", (2,)), ("held", "i2", (2, 2)),
]
WIDE = np.dtype([(name, "f8", shape) for name, _, shape in FIELDS])
COMPACT = np.dtype(FIELDS)


def make_builder(reference, library):
    pack = ctypes.CDLL(str(Path(library).resolve())).pack_tick
    ptr = ctypes.c_void_p
    pack.argtypes = [ptr, ctypes.c_size_t, ptr, ctypes.c_size_t,
                     ctypes.c_double, ctypes.c_int, ctypes.c_int]
    pack.restype = ctypes.c_int

    def build(t, state, status, items, powers, platforms, spawner, entity_ids, *, input_precision):
        args = (t, state, status, items, powers, platforms, spawner, entity_ids)
        if (input_precision == "collector3-f32-v1" and t.shape == (1,) and state.shape == (1, 2, 9)
                and items.shape == (1, 8, 19) and powers.shape == (1, 2, 4, 9)
                and platforms.shape == (1, 10, 5) and spawner.shape == (1, 12) and len(entity_ids) == 2
                and all(name in status and status[name].shape == (1, 2) for name in STATUS)):
            raw = np.concatenate([state.ravel(), *(status[k].ravel() for k in STATUS),
                                  items.ravel(), powers.ravel(), platforms.ravel(), spawner.ravel()], dtype=np.float32)
            output = np.empty(1, WIDE)
            if not np.isinf(raw).any() and pack(raw.ctypes.data, raw.nbytes, output.ctypes.data, output.nbytes,
                                                float(t[0]), *entity_ids):
                # Use NumPy's own float16 and integer conversions, including tie rounding.
                compact = output.astype(COMPACT)
                return {name: compact[name] for name in COMPACT.names}
        return reference(*args, input_precision=input_precision)
    return build


def install(cpu, library):
    # shared_policy forks a process per arena. Install only in that player's
    # process so the independent recorder audit still uses state_v6.build.
    api = cpu.state_v6
    builder = make_builder(api.build, library)
    base = cpu.CpuPlayer

    class TickInputPlayer(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.api is api and self.input_precision == api.INPUT_PRECISION:
                api.build = builder

    cpu.CpuPlayer = TickInputPlayer
