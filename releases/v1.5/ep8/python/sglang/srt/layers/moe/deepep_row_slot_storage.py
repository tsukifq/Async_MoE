"""Cold, exact byte layout for one bank's asynchronously cleared control state."""
from dataclasses import dataclass
from math import prod

# Keep payload/scratch/native state outside this bank-private allocation.
CONTROL_FIELDS = (
    ('row','seen'), ('row','order'), ('row','times'),
    ('row','source_starts'), ('row','source_counts'), ('row','consumed'),
    ('row','eos'), ('row','error'), ('row','completed_rows'),
    ('row','completed_prefix'), ('row','done'), ('row','iterations'),
    ('row','useful_iterations'), ('row','history_counts'), ('row','history_times'),
    ('token','returned'), ('token','snapshot_ready'), ('token','return_complete'),
    ('token','snapshot_error'), ('row','arrivals'), ('row','source_notices'),
    ('row','scatter_tickets'),
)


@dataclass(frozen=True)
class ControlField:
    owner: str
    name: str
    shape: tuple
    itemsize: int
    offset: int
    nbytes: int


def control_layout(specifications):
    if [(s[0],s[1]) for s in specifications] != list(CONTROL_FIELDS):
        raise ValueError('exact finite-slot reset field coverage required')
    cursor, fields = 0, []
    for owner,name,shape,itemsize in specifications:
        shape=tuple(shape)
        if itemsize not in (4,8) or not shape or any(type(n)is not int or n<=0 for n in shape):
            raise ValueError('nonempty int32/int64 control tensors required')
        cursor=(cursor+7)//8*8
        nbytes=prod(shape)*itemsize
        fields.append(ControlField(owner,name,shape,itemsize,cursor,nbytes))
        cursor+=nbytes
    return tuple(fields),(cursor+7)//8*8
