import unittest
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from churn import merge_customers, pipeline, shortlist


class Checks(unittest.TestCase):
    def setUp(self):
        self.a = pd.DataFrame(dict(customerID=['a','b','c'], tenure=[0,2,4],
                                   SeniorCitizen=[0,1,0], Contract=['A','B','C']))
        self.b = pd.DataFrame(dict(customerID=['b','c','a'], Churn=['Yes','No','No'],
                                   MonthlyCharges=[20,30,10], TotalCharges=['40','120',' ']))

    def test_alignment(self):
        x, y = merge_customers(self.a,self.b)
        self.assertEqual(y.tolist(), [0,1,0])
        self.assertTrue(np.isnan(x.TotalCharges.iloc[0]))
        self.assertFalse({'customerID','Churn'} & set(x.columns))

    def test_invalid_keys(self):
        for value in ['b', 'z', None]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                merge_customers(self.a.assign(customerID=[value,'b','c']), self.b)

    def test_bad_label(self):
        with self.assertRaises(ValueError):
            merge_customers(self.a, self.b.assign(Churn=['Yes','No','Unknown']))

    def test_unseen_category(self):
        x, y = merge_customers(self.a,self.b)
        model = pipeline(LogisticRegression(), x.columns).fit(x.iloc[:2],y.iloc[:2])
        self.assertEqual(model.predict(x.iloc[2:]).shape, (1,))

    def test_ranking(self):
        result = shortlist(np.array([1,0,1,0,0]), [.3,.1,.9,.5,.2], .4)
        self.assertEqual(result['reviewed'],2)
        self.assertEqual(result['churners_found'],1)
        self.assertAlmostEqual(result['lift'],1.25)
