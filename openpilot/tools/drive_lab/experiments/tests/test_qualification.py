import unittest

from experiments.qualify import choose, disjoint_seed, PER_GROUP
from experiments.screen import PER_FAMILY, SEED
from openpilot.tools.e2e_sim.challenge import sample_suite


class Qualify(unittest.TestCase):
    def test_no_overlap(self):
        old={v.seed for v in sample_suite('dev',SEED,PER_FAMILY)+sample_suite('dev',1337,1)}
        new={v.seed for v in sample_suite('dev',disjoint_seed(),PER_GROUP)}
        self.assertEqual(len(new),28)
        self.assertFalse(old&new)

    def test_rule(self):
        data=dict(collision=2,full_pass=23,red_light_run=1,stop_sign_miss=0)
        for patch in ({},{'collision':1,'full_pass':22},{'full_pass':24,'red_light_run':2},{'full_pass':24,'collision':3}):
            self.assertEqual(choose(data,dict(data,**patch)),'base')
        self.assertEqual(choose(data,dict(data,collision=1)),'adapted')
        self.assertEqual(choose(data,dict(data,full_pass=24)),'adapted')
