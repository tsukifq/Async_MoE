"""Compare the Hopper C4 selector with independent CPU ordering and page mapping."""
import argparse
import json
import math
import random
import struct


def float_key(value):
    bits, = struct.unpack("<I", struct.pack("<f", value))
    magnitude = bits & 0x7fffffff
    if magnitude > 0x7f800000:
        return 0
    if magnitude == 0:
        return 0x80000000
    return (~bits & 0xffffffff) if bits >> 31 else (bits ^ 0x80000000)


def reference(scores, k):
    # All numeric scores outrank NaNs. Break equal scores by logical position.
    order = sorted(range(len(scores)), key=lambda i: (math.isnan(scores[i]),
                   -scores[i] if not math.isnan(scores[i]) else 0.0, i))
    return sorted(order[:k]) + [-1] * max(0, k-len(scores))


def radix(scores, k):
    if len(scores) <= k:
        return list(range(len(scores))) + [-1] * (k-len(scores))
    keys = list(map(float_key, scores))
    prefix = mask = 0
    need = k
    for shift in (24, 16, 8, 0):
        histogram = [0]*256
        for key in keys:
            if key & mask == prefix:
                histogram[(key >> shift) & 255] += 1
        for bucket in range(255, -1, -1):
            if need <= histogram[bucket]:
                prefix |= bucket << shift
                break
            need -= histogram[bucket]
        mask |= 255 << shift
    chosen = []
    for pos, key in enumerate(keys):
        if key > prefix:
            chosen.append(pos)
        elif key == prefix and need:
            chosen.append(pos)
            need -= 1
    return chosen


def check(k, width, page_size, cuda):
    rng = random.Random(k+width+page_size)
    lengths = [0, 1, k-1, k, k+1, width, width, width]
    data = [[float(rng.randint(-241, 241)) for _ in range(width)] for _ in lengths]
    edge = [float("nan"), -float("nan"), float("-inf"), -0., 0., float("inf")]
    data[4] = [edge[i%len(edge)] for i in range(width)]
    data[5] = [edge[i%len(edge)] for i in range(width)]
    data[6] = [float("nan") for _ in range(width)]
    data[7] = [struct.unpack("<f",struct.pack("<I", rng.getrandbits(32)))[0] for _ in range(width)]
    expected = [reference(row[:length], k) for row,length in zip(data,lengths)]
    assert expected == [radix(row[:n], k) for row,n in zip(data,lengths)]
    pages = [list(range((width+page_size-1)//page_size)) for _ in lengths]
    for row in pages:
        rng.shuffle(row)
    physical = [[(page[i//page_size]*page_size+i%page_size if i>=0 else -1) for i in row]
                for page,row in zip(pages,expected)]
    if cuda:
        import torch
        from sglang.kernels.ops.attention.dsv4.topk import topk_transform_paged
        scores = torch.empty(len(lengths),width+32,device="cuda")[:,:width]
        scores.copy_(torch.tensor(data))
        lens = torch.tensor(lengths,dtype=torch.int32,device="cuda")
        tables = torch.empty(len(lengths),len(pages[0])+3,dtype=torch.int32,device="cuda")[:,:len(pages[0])]
        tables.copy_(torch.tensor(pages,dtype=torch.int32))
        out = torch.empty((len(lengths),k),device="cuda",dtype=torch.int32)
        raw = torch.empty_like(out)
        for want_raw in (True,False,True):
            out.fill_(-17)
            raw.fill_(-17)
            topk_transform_paged(scores,lens,tables,out,page_size,raw if want_raw else None,stable_c4=True)
            assert out.cpu().tolist()==physical
            if want_raw:
                assert raw.cpu().tolist()==expected
    return dict(k=k,width=width,page_size=page_size,rows=len(lengths))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args=parser.parse_args()
    cases=[(17,1031,1),(512,1024,64),(512,16385,64),(1024,8193,1)]
    print(json.dumps(dict(device=args.device,cases=[check(*x,args.device=="cuda") for x in cases])))
