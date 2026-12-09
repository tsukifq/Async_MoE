"""CPU subscriber proves real all-rank KV event traffic; never touches CUDA."""
import collections
import json
import threading
import time

import msgspec
import zmq


def decode(rank, frames):
    if len(frames) != 3:
        raise ValueError('KV publication must contain three frames')
    batch = msgspec.msgpack.decode(frames[2])
    if len(batch) != 3 or batch[2] != rank:
        raise ValueError('KV batch rank mismatch')
    return int.from_bytes(frames[1], 'big', signed=True), batch[0], collections.Counter(e[0] for e in batch[1])


class KVObserver:
    def __init__(self, host, base_port, path):
        self.host, self.base_port, self.path = host, base_port, path
        self.done = threading.Event()
        self.lock = threading.Lock()
        self.counts = {str(d): collections.Counter() for d in range(8)}
        self.errors = []
        self.last_seq = {}

    def start(self):
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        return self

    def run(self):
        context = zmq.Context()
        sockets = []
        try:
            poller = zmq.Poller()
            for d in range(8):
                sock = context.socket(zmq.SUB)
                sock.setsockopt(zmq.SUBSCRIBE, b'')
                sock.connect(f'tcp://{self.host}:{self.base_port+d}')
                sockets.append(sock)
                poller.register(sock, zmq.POLLIN)
            with self.path.open('x') as stream:
                while not self.done.is_set():
                    for sock, _ in poller.poll(200):
                        rank = sockets.index(sock)
                        frames = sock.recv_multipart()
                        seq, publisher_time, events = decode(rank, frames)
                        if rank in self.last_seq and seq <= self.last_seq[rank]:
                            raise ValueError('KV publication sequence did not advance')
                        self.last_seq[rank] = seq
                        with self.lock:
                            self.counts[str(rank)].update(events)
                        stream.write(json.dumps(dict(monotonic_ns=time.monotonic_ns(), rank=rank, seq=seq,
                                                     publisher_time=publisher_time, events=dict(events)))+'\n')
                        stream.flush()
        except BaseException as error:
            self.errors.append(repr(error))
        finally:
            for sock in sockets:
                sock.close(linger=0)
            context.term()

    def receipt(self, require_all=False):
        with self.lock:
            counts = {d: dict(c) for d, c in self.counts.items()}
        active = [int(d) for d, c in counts.items() if c.get('BlockStored', 0)]
        valid = not self.errors and (not require_all or active == list(range(8)))
        return dict(valid=valid, all8_stored=active == list(range(8)), counts=counts,
                    errors=list(self.errors), interpretation='Independent observer, real publisher stream; does not replace gateway subscriptions')

    def stop(self):
        self.done.set()
        self.thread.join(timeout=10)
        if self.thread.is_alive():
            self.errors.append('subscriber did not exit')
        return self.receipt()
