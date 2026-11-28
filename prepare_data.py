import argparse
import os
import time
from multiprocessing import Pool, cpu_count
import numpy as np
_enc = None

def _init_worker():
    global _enc
    import tiktoken
    _enc = tiktoken.get_encoding('gpt2')

def _encode_batch(texts):
    ids = []
    for t in texts:
        ids.extend(_enc.encode_ordinary(t))
        ids.append(_enc.eot_token)
    return np.array(ids, dtype=np.uint16)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--train-tokens', type=float, default=5000000000.0)
    ap.add_argument('--val-tokens', type=float, default=50000000.0)
    ap.add_argument('--dataset', default='HuggingFaceFW/fineweb-edu')
    ap.add_argument('--subset', default='sample-10BT')
    ap.add_argument('--docs-per-batch', type=int, default=256)
    args = ap.parse_args()
    from datasets import load_dataset
    os.makedirs(args.out, exist_ok=True)
    targets = [('val.bin', int(args.val_tokens)), ('train.bin', int(args.train_tokens))]
    ds = load_dataset(args.dataset, name=args.subset, split='train', streaming=True)

    def doc_batches():
        batch = []
        for row in ds:
            batch.append(row['text'])
            if len(batch) == args.docs_per_batch:
                yield batch
                batch = []
        if batch:
            yield batch
    batches = doc_batches()
    nproc = max(1, cpu_count() - 1)
    start = time.time()
    with Pool(nproc, initializer=_init_worker) as pool:
        encoded = pool.imap(_encode_batch, batches, chunksize=4)
        for (fname, target) in targets:
            path = os.path.join(args.out, fname)
            written = 0
            last_report = 0
            with open(path, 'wb') as f:
                for arr in encoded:
                    if written >= target:
                        break
                    if written + len(arr) > target:
                        arr = arr[:target - written]
                    f.write(arr.tobytes())
                    written += len(arr)
                    if written - last_report >= 100000000:
                        rate = written / (time.time() - start)
                        print(f'{fname}: {written / 1000000000.0:.2f}B/{target / 1000000000.0:.2f}B tokens ({rate / 1000000.0:.1f}M tok/s)', flush=True)
                        last_report = written
            if written != target:
                raise RuntimeError(f'Dataset ended early: {fname} has {written} tokens, expected {target}')
            gb = os.path.getsize(path) / 1024 ** 3
            print(f'DONE {fname}: {written:,} tokens, {gb:.2f} GB', flush=True)
        pool.terminate()
    print(f'Total time: {(time.time() - start) / 60:.1f} min', flush=True)
if __name__ == '__main__':
    main()
    import sys as _sys
    _sys.stdout.flush()
    _sys.stderr.flush()
    os._exit(0)
