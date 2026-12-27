"""Private exact 2D triangle projection area path, disabled by default."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass,field
from os import getpid
import numpy as np
from elisa import settings,utils
@dataclass
class AreaState:
    audit:bool=False
    owner_pid:int=field(default_factory=getpid)
    calls:int=0
    fallback:int=0
    audited:int=0
_state=ContextVar('elisa_projection_area',default=None)
@contextmanager
def experimental_projected_area(enabled=True,*,audit=False):
    if enabled and (settings.NUMBER_OF_PROCESSES!=1 or settings.NUMBER_OF_MCMC_PROCESSES!=1):raise ValueError('projection area requires serial computation')
    s=AreaState(audit) if enabled else None;token=_state.set(s)
    try:yield s
    finally:_state.reset(token)
def active_state(binary):
    s=_state.get()
    if s is None or s.owner_pid!=getpid():return None
    if settings.NUMBER_OF_PROCESSES!=1 or settings.NUMBER_OF_MCMC_PROCESSES!=1:return None
    if binary.eccentricity!=0 or binary.has_spots() or binary.has_pulsations():return None
    if binary.morphology not in ('detached','semi-detached','over-contact'):return None
    if not all(getattr(binary,c).synchronicity==1 for c in settings.BINARY_COUNTERPARTS):return None
    return s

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
