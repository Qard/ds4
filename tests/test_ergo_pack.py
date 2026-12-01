import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('ergo_probe', Path(__file__).parents[1]/'gguf-tools/ergo_probe.py')
pack = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pack)

class ErgoPackTests(unittest.TestCase):
    def test_adjacent_checkpoint_nibbles_become_split_gguf_nibbles(self):
        # HF stores values 0,1,...,15,0,1,...,15 as adjacent low/high nibbles.
        packed = bytes([i | ((i+1)<<4) for i in range(0,16,2)]*2)
        actual = pack.pack_mxfp4(packed, bytes([127]))
        self.assertEqual(actual, bytes([127])+bytes([i | (i<<4) for i in range(16)]))

    def test_block_scales_stay_attached(self):
        result = pack.pack_mxfp4(bytes([0x21]*16+[0x43]*16),bytes([120,130]))
        self.assertEqual(result,bytes([120])+bytes([0x11,0x22]*8)+bytes([130])+bytes([0x33,0x44]*8))

    def test_rejects_partial_or_mismatched_blocks(self):
        for codes,scales in ((b'',b''),(bytes(15),bytes(1)),(bytes(32),bytes(1))):
            with self.assertRaises(ValueError): pack.pack_mxfp4(codes,scales)

if __name__ == '__main__': unittest.main()
