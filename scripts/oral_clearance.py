"""Render-only corrective for the fitted GNM oral socket, in neutral metres."""
import numpy as np


def cavity_offset(rest, faces, material_ids, retreat=.012, feather=.005):
    """Preserve the  mesh boundary, taper displacement to the internal socket.

    Blender-space +Y is posterior. This is an art corrective, not a physical
    collision solver; callers rotate it with the fitted head pose.
    """
    result = np.zeros_like(rest)
    socket = faces[material_ids == 9]
    ids = np.unique(socket)
    boundary = np.intersect1d(ids, faces[material_ids != 9])
    if not len(ids) or not len(boundary):
        raise ValueError('Oral socket needs a shared boundary')
    distance = np.min(np.linalg.norm(rest[ids, None] - rest[boundary][None], axis=-1), axis=1)
    weight = np.clip(distance / feather, 0, 1)
    result[ids, 1] = retreat * weight**2 * (3 - 2 * weight)
    return result
