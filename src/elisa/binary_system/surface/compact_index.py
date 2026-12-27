"""Exact NumPy vertex-index/membership prototype; not integrated into ELISa."""
import numpy as np
def prepare(faces,indices,n_points):
    """Sorted unique vertex IDs, same dtype; None means original fallback."""
    faces=np.asarray(faces);indices=np.asarray(indices)
    if faces.ndim!=2 or faces.shape[1]!=3 or faces.dtype.kind not in "iu":return None
    if indices.ndim!=1 or indices.dtype.kind not in "iub":return None
    if indices.dtype.kind=="b" and indices.size!=len(faces):return None
    if indices.dtype.kind!="b" and indices.size and (indices.min()<0 or indices.max()>=len(faces)):return None
    if not isinstance(n_points,(int,np.integer)) or n_points<0:return None
    visible=faces[indices]
    if n_points>max(4096,8*visible.size):return None
    if visible.size and (visible.min()<0 or visible.max()>=n_points):return None
    used=np.zeros(n_points,dtype=bool);used[visible.ravel()]=True
    return visible,np.flatnonzero(used).astype(faces.dtype,copy=False)
def masks(n_faces,indices,n_points,visible_faces,selected_ids,*,dissimilar=False):
    """Selected IDs must come from prepared IDs, e.g. unchanged hull test."""
    ids=np.asarray(selected_ids);idx=np.asarray(indices)
    if ids.ndim!=1 or ids.dtype.kind not in "iu":raise ValueError("integer selected IDs required")
    if ids.size and (ids.min()<0 or ids.max()>=n_points):raise ValueError("selected IDs out of bounds")
    lut=np.zeros(n_points,dtype=bool);lut[ids]=True
    membership=lut[visible_faces]
    full=np.zeros(n_faces,dtype=bool);full[idx]=np.all(membership,axis=1)
    if dissimilar:
        invisible=np.zeros_like(full);partial=full.copy();partial[idx]=~full[idx]
    else:
        invisible=np.ones_like(full);invisible[idx]=~np.any(membership,axis=1);partial=~(full|invisible)
    return full,invisible,partial
def reference(faces,indices,selected_ids,*,dissimilar=False):
    """ELISa-style original dense sentinel rows + np.isin reference."""
    hidden=np.full(faces.shape,-1,dtype=np.int64);hidden[indices]=faces[indices]
    membership=np.isin(hidden,selected_ids);full=np.all(membership,axis=1)
    if dissimilar:
        invisible=np.zeros(full.shape,dtype=bool);partial=full.copy();partial[indices]=~partial[indices]
    else:
        invisible=np.all(~membership,axis=1);partial=~(full|invisible)
    return full,invisible,partial

# Private, explicitly scoped native integration; default off.
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass,field
from os import getpid
from elisa import settings
@dataclass
class IndexState:
    audit:bool=False
    allow_dissimilar:bool=False
    owner_pid:int=field(default_factory=getpid)
    similar:int=0
    dissimilar:int=0
    fallback:int=0
    audited:int=0
_state=ContextVar('elisa_compact_index',default=None)
@contextmanager
def experimental_compact_index(enabled=True,*,audit=False,allow_dissimilar=False):
    if enabled and (settings.NUMBER_OF_PROCESSES!=1 or settings.NUMBER_OF_MCMC_PROCESSES!=1):raise ValueError('compact index requires serial computation')
    state=IndexState(audit,allow_dissimilar) if enabled else None;token=_state.set(state)
    try:yield state
    finally:_state.reset(token)
def active_state(binary):
    state=_state.get()
    if state is None or state.owner_pid!=getpid():return None
    if settings.NUMBER_OF_PROCESSES!=1 or settings.NUMBER_OF_MCMC_PROCESSES!=1:return None
    if binary.eccentricity!=0 or binary.has_spots() or binary.has_pulsations():return None
    if binary.morphology not in ('detached','semi-detached','over-contact'):return None
    if not all(getattr(binary,c).synchronicity==1 for c in settings.BINARY_COUNTERPARTS):return None
    return state

def prepare_object(obj):
    if not all(isinstance(getattr(obj,k,None),np.ndarray) for k in ('normals','faces','points','indices')):return None
    if obj.normals.shape!=obj.faces.shape or obj.points.ndim!=2 or obj.points.shape[1]!=3:return None
    return prepare(obj.faces,obj.indices,len(obj.points))

def native_masks(obj,selected_ids,prepared,state,*,dissimilar):
    visible,all_ids=prepared
    result=masks(len(obj.faces),obj.indices,len(obj.points),visible,selected_ids,dissimilar=dissimilar)
    if state.audit:
        ref=reference(obj.faces,obj.indices,selected_ids,dissimilar=dissimilar)
        for a,b in zip(result,ref):
            assert a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
        state.audited+=1
    if dissimilar:state.dissimilar+=1
    else:state.similar+=1
    return result
