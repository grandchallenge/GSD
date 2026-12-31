import unittest
from qualify import *
from audit import audit, Path
from challenge import challenge
class Qualification(unittest.TestCase):
    def test_isolation(self):
        for i in range(1598):
            a,b=split(41000+i)
            self.assertEqual(len(b),16)
            self.assertEqual(sorted([*a,*b]),list(range(64)))
    def test_fixture(self):
        a,b=split(8)
        self.assertTrue(np.array_equal(predict(STATES[a],(STATES[a][:,[1,2,0]]+1)%4,STATES[b]),
                                      (STATES[b][:,[1,2,0]]+1)%4))
    def test_replay(self):
        for f,fn in [('audit',audit),('qualification',evaluate),('challenge',challenge)]:
            expected=json.loads(Path(__file__).with_name(f+'.json').read_text())
            self.assertEqual(json.loads(json.dumps(fn())),expected)
if __name__=='__main__':unittest.main()
