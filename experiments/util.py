"""Small helpers shared by the experiment scripts."""


def flip_bit(key, pos):
    """Flip bit pos (0 = most significant) of a 64-byte key."""
    k = int.from_bytes(key, "big") ^ (1 << (511 - pos))
    return k.to_bytes(64, "big")
