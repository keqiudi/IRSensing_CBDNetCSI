"""Pack the manifest's Hampel RGB PNGs as raw uint8 arrays for MATLAB."""

from hashlib import sha256
import os

import numpy as np
from PIL import Image
from scipy.io import savemat

from extract_actions import KS
from payload import ROOT, SINRS
from verify_data import table


def prepare():
    output = ROOT / 'runtime' / 'v4b_inputs'
    output.mkdir(exist_ok=True)
    for sinr in SINRS:
        manifest = table(ROOT / 'data' / f'manifest_{sinr}dB.csv')
        for k in KS:
            rows = sorted((row for row in manifest if int(row['k']) == k),
                          key=lambda row: row['sample_id'])
            ids = [row['sample_id'] for row in rows]
            assert len(rows) == len(set(ids)) == 732
            pixels = np.empty((len(rows), 500, 30, 3), dtype=np.uint8)
            for index, row in enumerate(rows):
                with Image.open(ROOT / row['image_path']) as image:
                    assert image.mode == 'RGB' and image.size == (30, 500)
                    pixels[index] = np.asarray(image)
            digest = sha256('\n'.join(ids).encode('utf-8'))
            digest.update(pixels)
            target = output / f'{sinr}dB_K{k}.mat'
            partial = target.with_suffix('.mat.part')
            try:
                savemat(partial, {'pixels': np.moveaxis(pixels, 0, -1),
                                  'sampleIDs': np.array(ids, dtype=object),
                                  'inputDigest': digest.hexdigest()}, appendmat=False)
                os.replace(partial, target)
            finally:
                partial.unlink(missing_ok=True)
            print(f'{target.stem}: {len(ids)} Hampel RGB PNGs, {digest.hexdigest()}', flush=True)


if __name__ == '__main__':
    prepare()
