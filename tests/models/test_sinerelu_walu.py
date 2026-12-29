#!/usr/bin/env python3

import io
import unittest

import torch

from yolox.exp import get_exp
from yolox.models.network_blocks import BaseConv, SineReLU, SineReLUWaLU, WaLU, get_activation


class TestSineReLUWaLU(unittest.TestCase):
    def assert_walu_gradient(self, x, grad_output):
        reference = x.detach().clone().requires_grad_()
        expected, = torch.autograd.grad(WaLU()(reference), reference, grad_output)
        actual_input = x.detach().clone().requires_grad_()
        actual, = torch.autograd.grad(SineReLUWaLU()(actual_input), actual_input, grad_output)
        torch.testing.assert_close(actual, expected)
        return actual

    def test_activation_factory(self):
        for inplace in (True, False):
            activation = get_activation("sinerelu_walu", inplace=inplace)
            self.assertIsInstance(activation, SineReLUWaLU)
            self.assertEqual(activation.epsilon, 0.0025)
            self.assertEqual(list(activation.parameters()), [])
            self.assertEqual(list(activation.buffers()), [])

    def test_forward_matches_sinerelu(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            for shape in ((2, 4), (2, 3, 4, 5), (2, 0, 3), (0, 3)):
                for epsilon in (0.0025, 0.025):
                    with self.subTest(dtype=dtype, shape=shape, epsilon=epsilon):
                        x = torch.randn(shape, dtype=dtype, requires_grad=True)
                        expected = SineReLU(epsilon)(x)
                        activation = SineReLUWaLU(epsilon)
                        torch.testing.assert_close(activation(x), expected, rtol=0, atol=0)
                        with torch.no_grad():
                            actual = activation.eval()(x)
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                        self.assertFalse(actual.requires_grad)

    def test_backward_includes_gradients_through_means(self):
        x = torch.tensor([[-6., -2., 1., 9.]], dtype=torch.float64)
        grad_output = torch.tensor([[2., -3., 4., -5.]], dtype=x.dtype)
        actual = self.assert_walu_gradient(x, grad_output)
        torch.testing.assert_close(actual, torch.tensor([[1., -2., 1.5, -2.5]], dtype=x.dtype))

    def test_random_vector_jacobian_products(self):
        generator = torch.Generator().manual_seed(7)
        for dtype in (torch.float32, torch.float64):
            for shape in ((3, 19), (2, 3, 4, 5), (2, 0, 3), (0, 3)):
                with self.subTest(dtype=dtype, shape=shape):
                    x = torch.randn(shape, dtype=dtype, generator=generator)
                    grad_output = torch.randn(shape, dtype=dtype, generator=generator)
                    self.assert_walu_gradient(x, grad_output)

    def test_missing_signs_zeros_and_clipping_ties(self):
        cases = (
            [1., 3., 0.], [-1., -3., 0.], [0., 0., 0.],
            [2., 2., 2.], [-2., -2., -2.], [-2., -2., 3., 3.],
            [-6., -4., -2., 0., 1., 5., 9.],
        )
        for values in cases:
            with self.subTest(values=values):
                x = torch.tensor([values], dtype=torch.float64)
                grad_output = torch.linspace(-1, 2, x.numel(), dtype=x.dtype).reshape_as(x)
                self.assert_walu_gradient(x, grad_output)

    def test_low_precision_rounded_bounds(self):
        for dtype in (torch.float16, torch.bfloat16):
            step = torch.finfo(dtype).eps
            for sign in (-1, 1):
                x = sign * torch.tensor([[1., 1., 1. + step]], dtype=dtype)
                grad_output = torch.tensor([[2., -3., 4.]], dtype=dtype)
                with self.subTest(dtype=dtype, sign=sign):
                    self.assert_walu_gradient(x, grad_output)

    def test_large_low_precision_reductions_remain_finite(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = torch.empty(1, 2, 512, 256, dtype=dtype, requires_grad=True)
                with torch.no_grad():
                    x[:, 0] = -4.
                    x[:, 1] = 2.
                grad_output = torch.full_like(x, 7.)
                actual, = torch.autograd.grad(SineReLUWaLU()(x), x, grad_output)
                # FP32 reference avoids overflow in the native FP16 bound-gradient sum.
                reference = x.detach().float().requires_grad_()
                expected, = torch.autograd.grad(WaLU()(reference), reference, grad_output.float())
                self.assertTrue(torch.isfinite(actual).all())
                torch.testing.assert_close(actual, expected.to(dtype))

    def test_gradients_are_independent_of_other_samples(self):
        x = torch.tensor([[-6., -2., 1., 9.], [-100., -20., 10., 90.]])
        grad_output = torch.tensor([[2., -3., 4., -5.], [-9., 7., -4., 2.]])
        together = self.assert_walu_gradient(x, grad_output)
        separate = torch.cat([
            self.assert_walu_gradient(sample.unsqueeze(0), grad.unsqueeze(0))
            for sample, grad in zip(x, grad_output)
        ])
        torch.testing.assert_close(together, separate)

    def test_noncontiguous_inputs_and_gradients_are_not_modified(self):
        x = torch.tensor([[[[-6., -2.], [1., 9.]]]], dtype=torch.float64).transpose(2, 3)
        grad_output = torch.tensor([[[[2., -3.], [4., -5.]]]], dtype=x.dtype).transpose(2, 3)
        before, grad_before = x.clone(), grad_output.clone()
        self.assert_walu_gradient(x, grad_output)
        torch.testing.assert_close(x, before)
        torch.testing.assert_close(grad_output, grad_before)

    def test_eval_with_gradients_uses_the_same_surrogate(self):
        x = torch.tensor([[-6., -2., 1., 9.]], requires_grad=True)
        expected, = torch.autograd.grad(WaLU()(x).sum(), x)
        actual, = torch.autograd.grad(SineReLUWaLU().eval()(x).sum(), x)
        torch.testing.assert_close(actual, expected)

    def test_requires_a_batched_input(self):
        for shape in ((), (3,)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                SineReLUWaLU()(torch.zeros(shape))

    def test_inference_export_roundtrip(self):
        x = torch.tensor([[-6., -2., 1., 9.]])
        with torch.no_grad():
            exported = torch.export.export(SineReLUWaLU().eval(), (x,))
            buffer = io.BytesIO()
            torch.export.save(exported, buffer)
            buffer.seek(0)
            loaded = torch.export.load(buffer).module()
            torch.testing.assert_close(loaded(2 * x), SineReLU()(2 * x), rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_mixed_precision_optimizer_step(self):
        block = BaseConv(3, 8, 3, 1, act="sinerelu_walu").cuda()
        optimizer = torch.optim.SGD(block.parameters(), lr=0.01)
        scaler = torch.amp.GradScaler("cuda", init_scale=128)
        x = torch.randn(2, 3, 16, 16, device="cuda", requires_grad=True)
        before = block.conv.weight.detach().clone()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            y = block(x)
            loss = y.float().square().mean()
        self.assertEqual(y.dtype, torch.float16)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        self.assertTrue(torch.isfinite(x.grad).all())
        for parameter in block.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
        scaler.step(optimizer)
        scaler.update()
        self.assertFalse(torch.equal(before, block.conv.weight))

    def test_yolox_s_optimizer_step_and_sinerelu_checkpoint_loading(self):
        torch.manual_seed(0)
        exp = get_exp(exp_name="yolox-s")
        exp.merge(["act", "sinerelu_walu"])
        exp.num_classes = 3
        model = exp.get_model()
        blocks = [module for module in model.modules() if isinstance(module, BaseConv)]
        self.assertEqual(len(blocks), 74)
        self.assertTrue(all(isinstance(block.act, SineReLUWaLU) for block in blocks))
        # An early-warmup-sized step: the surrogate can amplify gradients.
        # This verifies integration, not convergence at a production LR.
        optimizer = torch.optim.SGD(model.parameters(), lr=0.00001)
        before = blocks[0].conv.weight.detach().clone()
        x = torch.randn(2, 3, 64, 64)
        targets = torch.tensor([[[0., 32., 32., 16., 16.]], [[1., 20., 20., 12., 12.]]])
        losses = model(x, targets)
        self.assertTrue(torch.isfinite(losses["total_loss"]))
        losses["total_loss"].backward()
        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
        optimizer.step()
        self.assertFalse(torch.equal(before, blocks[0].conv.weight))

        reference_exp = get_exp(exp_name="yolox-s")
        reference_exp.merge(["act", "sinerelu"])
        reference_exp.num_classes = 3
        reference = reference_exp.get_model().eval()
        reference.load_state_dict(model.state_dict())
        model.eval()
        with torch.no_grad():
            predictions = model(x)
            expected = reference(x)
        self.assertEqual(predictions.shape, (2, 84, 8))
        self.assertTrue(torch.isfinite(predictions).all())
        torch.testing.assert_close(predictions, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
