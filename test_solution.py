import json
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from utils import prepare, metric, validate, group_ids, choice_split
from decoder import combine, selection, blend_pools, BoundaryModel, core, groups_for, feats


class SolutionTests(unittest.TestCase):
    def test_blend(self):
        result = blend_pools([{'450': 4.}], [{'450': 0.}])
        self.assertEqual(result, [{'450': 1.}])
        with self.assertRaises(ValueError):
            blend_pools([{'450': 4.}], [{'500': 0.}])

    def test_none_and_agreement(self):
        self.assertEqual(selection([{'450': 0.}])[0][0], 'NONE')
        v7 = pd.DataFrame({'pred': ['450', '450', '450']})
        baseline = np.array(['NONE', 'NONE', '500'])
        p = combine(baseline, v7, [{'450': 5.}, {'450': .1}, {'450': 5.}])
        self.assertEqual(p['V8 choice'].tolist(), ['450', 'NONE', '500'])

    def test_agreement_threshold(self):
        v7 = pd.DataFrame({'pred': ['450'] * 3})
        baseline = np.array(['NONE'] * 3)
        score = np.log(4)
        pools = [{'450': score - 1e-8}, {'450': score}, {'450': score + 1e-8}]
        self.assertEqual(combine(baseline, v7, pools)['V8 choice'].tolist(),
                         ['NONE', '450', '450'])

    def test_group_split(self):
        rows = [chat(i, f'За {i + 100} рублей', str(i + 100)) for i in range(20)]
        rows.append(chat(20, '  ЗА  100 рублей ', '100'))
        rows.append(chat(20, 'Предлагаю 100 рублей', '100'))
        d = pd.DataFrame(rows)
        ids = group_ids(d)
        self.assertEqual(ids[0], ids[20])
        self.assertEqual(ids[20], ids[21])
        a, b, _ = choice_split(d)
        self.assertTrue(len(a) and len(b))
        self.assertEqual(sorted(np.r_[a, b]), list(range(len(d))))
        self.assertTrue(set(ids[a]).isdisjoint(ids[b]))

    def test_exact_answer(self):
        d = prepare(pd.DataFrame([dict(chat_id='007', vertical='Goods',
            target='450 рублей', payload=json.dumps([
                dict(side=True, text='500 рублей'),
                dict(side=False, text='За 450 рублей заберу')]))]))
        validate(d, pd.DataFrame({'chat_id':['007'], 'target_price':['450 рублей']}))
        with self.assertRaises(ValueError):
            validate(d, pd.DataFrame({'chat_id':['007'], 'target_price':['500 рублей']}))
        self.assertEqual(metric(d, ['450']).loc['Goods'], 0.)


def chat(i, text, target):
    return dict(chat_id=str(i).zfill(3), vertical='Goods', target=target,
                payload=json.dumps([{'side': False, 'text': text}, {'side': True, 'text': 'Ок'}], ensure_ascii=False))


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        rows = []
        for i in range(120):
            n = 5 + i % 40
            rows.append(chat(i, f'За {n} тысяч руб заберу', f'{n} тысяч'))
        self.train = pd.DataFrame(rows)
        self.m = BoundaryModel().fit(self.train)

    def test_core(self):
        self.assertEqual(core('12 500 ₽'), '12500')
        self.assertIsNone(core('миллион'))

    def test_groups_nested_variants(self):
        g = groups_for(self.train.payload[0], '5 тысяч', 'Goods')
        self.assertTrue(len(g[0][1]) >= 2)

    def test_fix_and_keep(self):
        p = self.train.payload[3]
        self.assertEqual(self.m.refine(p, 'Goods', '8'), '8 тысяч')
        self.assertEqual(self.m.refine(p, 'Goods', '8 тысяч'), '8 тысяч')
        self.assertEqual(self.m.refine(p, 'Goods', 'NONE'), 'NONE')

    def test_boundary_threshold(self):
        payload = chat(0, 'За 450р заберу', '450р')['payload']
        for score, expected in [(1.99, '450'), (2.0, '450'), (2.01, '450р')]:
            with self.subTest(score=score):
                with patch.object(self.m, '_score',
                                  side_effect=lambda t, s, e, v: score if t[s:e] == '450р' else 0.):
                    self.assertEqual(self.m.refine(payload, 'Goods', '450'), expected)

    def test_original_suffix_feature(self):
        for text, expected in [('1500', 1), ('1500р', 0), ('1500 р', 1)]:
            self.assertEqual(feats(text, 0, len(text), 'Goods')['sufspace'], expected)

    def test_unknown_answer_untouched(self):
        self.assertEqual(self.m.refine(self.train.payload[0], 'Goods', '999'), '999')


if __name__ == "__main__":
    unittest.main()
