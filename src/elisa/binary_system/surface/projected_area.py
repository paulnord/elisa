"""Private exact 2D triangle projection area path, disabled by default."""
from dataclasses import dataclass
import numpy as np
from elisa import utils
@dataclass
class AreaState:
    audit:bool=False
    calls:int=0
    fallback:int=0
    audited:int=0

def areas(points,faces):
    """Only stock float64 2D coordinates, nonnegative valid triangular indices.
    Preserve stock norm sqrt(square), not abs or fused operations.
    None means original implementation; caller owns numeric error policy.
    """
    if not isinstance(points,np.ndarray) or points.dtype!=np.dtype('float64') or points.ndim!=2 or points.shape[1]!=2:return None
    if not isinstance(faces,np.ndarray) or faces.ndim!=2 or faces.shape[1]!=3 or faces.dtype.kind not in 'iu':return None
    if faces.size and (faces.min()<0 or faces.max()>=len(points)):return None
    a=points[faces[:,0]];b=points[faces[:,1]];c=points[faces[:,2]]
    # Finite coordinates alone do not guarantee finite differences. Stock 3D
    # cross may evaluate 0*inf when subtraction overflows, whereas 2D does
    # not. Reject this domain before subtraction, preserving stock warnings.
    limit=np.finfo(np.float64).max/2
    if not all((np.abs(v)<=limit).all() for v in (a,b,c)):return None
    e=b-a;f=c-a;cross=e[:,0]*f[:,1]-e[:,1]*f[:,0]
    return 0.5*np.sqrt(cross*cross)

def native_areas(points,faces,state):
    new=areas(points,faces)
    if new is None:
        state.fallback+=1
        return utils.triangle_areas(triangles=faces,points=np.column_stack((points,np.zeros(points.shape[0]))))
    state.calls+=1
    if state.audit:
        ref=utils.triangle_areas(triangles=faces,points=np.column_stack((points,np.zeros(points.shape[0]))))
        assert new.shape==ref.shape and new.dtype==ref.dtype and new.tobytes()==ref.tobytes()
        state.audited+=1
    return new
