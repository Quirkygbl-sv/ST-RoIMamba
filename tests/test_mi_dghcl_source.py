# Tests the source MI-DGHCL equations, fold boundaries, sampling and model replay.

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from models.mi_dghcl_source import MIDGHCLSource, domain_alignment, hyperbolic_contrast, objective
from training.source.mi_dghcl import RegionBank, Trials, balanced_rows, configure
from training.source.methods import MODELS


def settings(dataset="bcic2a", protocol="LOSO"):
    defaults = {"bcic2a": (250, 4), "openbmi": (250, 2), "ma2020": (200, 3)}
    hz, classes = defaults[dataset]
    cfg = dict(dataset=dataset, protocol=protocol, classes=classes, hz=hz, seed=42,
               batch=64, stream=False, augment=False)
    configure(cfg)
    return cfg


class RegionalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)

    def test_registration_and_protocols(self):
        self.assertIn("mi_dghcl", MODELS)
        for dataset, slices in (("bcic2a", 12), ("openbmi", 16), ("ma2020", 16)):
            for protocol in ("SD", "SI", "LOSO"):
                cfg = settings(dataset, protocol)
                self.assertEqual(cfg["slices"], slices)
                self.assertEqual(cfg["alignment"] > 0, protocol == "LOSO")
                self.assertGreater(cfg["contrast"], 0)
                self.assertEqual(cfg["batch"], 64)
                self.assertEqual(len(cfg["bands"]), 9)

    def test_complete_balanced_epochs(self):
        for count, trials in [(6, 576), (39, 400), (18, 900), (2, 576), (14, 400), (6, 900), (3, 22)]:
            people = np.repeat(np.arange(count), trials)
            groups = list(balanced_rows(people, 64, np.random.default_rng(42)))
            np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(len(people)))
            for rows in groups:
                self.assertLessEqual(len(rows), 64)
                _, sizes = np.unique(people[rows], return_counts=True)
                self.assertGreaterEqual(len(sizes), 2)
                self.assertGreaterEqual(min(sizes), 2)
                self.assertLessEqual(np.ptp(sizes), 2)

    def test_domain_pairs(self):
        z = torch.randn(15, 6, dtype=torch.float64, requires_grad=True)
        people = torch.tensor([1]*4 + [2]*5 + [3]*6)
        covs = [torch.cov(z[people == i].T) for i in (1, 2, 3)]
        pairs = [(a-b).square().sum() / (4 * 6**2)
                 for i, a in enumerate(covs) for b in covs[i+1:]]
        loss = domain_alignment(z, people, 20)
        torch.testing.assert_close(loss, torch.stack(pairs).mean())
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_printed_contrastive_equation(self):
        v = torch.tensor([[0., 0.], [1., 0.], [0., 2.], [2., 2.], [0., 3.]],
                         dtype=torch.float64, requires_grad=True)
        labels = torch.tensor([0, 0, 0, 1, 2])
        loss = hyperbolic_contrast(v, labels, .1, .1)
        norms = v.detach().norm(dim=1, keepdim=True).clamp_min(1e-8)
        h = v.detach() * torch.tanh(.1**.5 * norms) / (2 * norms)
        expected = 0.
        for a in h[:3]:
            values = []
            for b in h[:3]:
                delta = 2 * .1 * (a-b).square().sum()
                denom = (1 - .1*a.dot(a)) * (1 - .1*b.dot(b))
                values.append(-torch.acosh(1 + delta/denom) / (.1**.5 * .1))
            values = torch.stack(values)
            expected += values.logsumexp(0) - values.sum()/2
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(torch.isfinite(v.grad).all())
        self.assertEqual(hyperbolic_contrast(v, torch.arange(5), .1, .1).item(), 0.)

    def test_alignment_boundaries_and_streaming(self):
        people = np.array([1, 1, 2, 2, 3, 3])
        x = np.random.default_rng(8).normal(size=(6, 3, 1000))
        x[:, 2] = x[:, 1]
        train, held = np.arange(4), np.arange(4, 6)
        ds = SimpleNamespace(index=SimpleNamespace(subject=SimpleNamespace(to_numpy=lambda **kw: people)), hz=250)
        view = SimpleNamespace(ds=ds, parcel_names=list("abc"), read=lambda ids: (x[ids], None),
                               batches=lambda ids: [(x[ids], None)])
        cfg = settings()
        bank = RegionBank(view, cfg)
        bank.fit(train, cfg["ea_floor"])
        matrices = bank.matrices.copy()
        transformed = matrices[-1] @ x[train]
        pooled = np.mean(transformed @ transformed.transpose(0, 2, 1), axis=0) / 1000
        np.testing.assert_allclose(np.linalg.eigvalsh(pooled), [0., 1., 1.], atol=1e-8)
        x[held] *= 100
        bank.fit(train, cfg["ea_floor"])
        np.testing.assert_array_equal(matrices, bank.matrices)
        self.assertEqual(set(bank.lookup), {1, 2})
        cached = Trials(bank, held, cfg)
        stream = Trials(bank, held, dict(cfg, stream=True))
        self.assertEqual(cached.shape, (2, 9, 3, 1000))
        np.testing.assert_allclose(cached[:], stream[:])
        bank.matrices[:-1] = np.nan
        np.testing.assert_allclose(cached[:], stream[:])

    def test_scans_restore_order(self):
        cfg = settings()
        layer = MIDGHCLSource(4, cfg).scans[0].eval()
        for param in layer.mamba.parameters():
            nn.init.zeros_(param)
        tokens = torch.randn(2, 12, cfg["width"])
        torch.testing.assert_close(layer(tokens), 3*tokens)

    def test_forward_gradient_and_replay(self):
        for dataset in ("bcic2a", "ma2020", "openbmi"):
            cfg = settings(dataset)
            model = MIDGHCLSource(5, cfg)
            x = torch.randn(4, 9, 5, cfg["hz"] * 4)
            y, subjects = torch.tensor([0, 1, 0, 1]), torch.tensor([1, 1, 2, 2])
            loss, logits, parts = objective(model, x, y, subjects, cfg)
            self.assertEqual(logits.shape, (4, cfg["classes"]))
            self.assertTrue(torch.isfinite(parts).all())
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
            clone = MIDGHCLSource(5, cfg)
            clone.load_state_dict(model.state_dict())
            with torch.no_grad():
                cpu = clone.eval()(x)
                torch.testing.assert_close(model.eval()(x), cpu)
                torch.testing.assert_close(cpu.exp().sum(1), torch.ones(4))
                if torch.cuda.is_available():
                    torch.testing.assert_close(model.cuda()(x.cuda()).cpu(), cpu, atol=1e-4, rtol=1e-4)
