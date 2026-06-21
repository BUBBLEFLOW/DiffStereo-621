import torch


def mean_flat(tensor):
    return tensor.mean(dim=list(range(1, len(tensor.shape))))


class FlowMatching:
    def __init__(self, num_timesteps=1000, sampling_steps=50):
        self.num_timesteps = num_timesteps
        self.sampling_steps = sampling_steps

    def _model_t(self, t_cont):
        return t_cont * (self.num_timesteps - 1)

    def _extract_time(self, t_cont, x):
        return t_cont.view(-1, *([1] * (len(x.shape) - 1)))

    def training_losses(
        self,
        model,
        x_start,
        t=None,
        model_kwargs=None,
        noise=None,
        channel_weights=None,
    ):
        if model_kwargs is None:
            model_kwargs = {}
        if noise is None:
            noise = torch.randn_like(x_start)
        if t is None:
            t_cont = torch.rand(x_start.shape[0], device=x_start.device)
        else:
            t_cont = (t.float() + torch.rand_like(t.float())) / self.num_timesteps

        t_view = self._extract_time(t_cont, x_start)
        x_t = (1.0 - t_view) * noise + t_view * x_start
        target_v = x_start - noise

        model_output = model(x_t, self._model_t(t_cont), **model_kwargs)
        if model_output.shape[1] == target_v.shape[1] * 2:
            model_output, _ = torch.split(model_output, target_v.shape[1], dim=1)

        if model_output.shape != target_v.shape:
            raise RuntimeError(
                f"Flow Matching model output shape {model_output.shape} "
                f"does not match target velocity shape {target_v.shape}."
            )

        squared_error = (model_output - target_v) ** 2
        unweighted_loss = mean_flat(squared_error)
        if channel_weights is not None:
            channel_weights = channel_weights.to(
                device=squared_error.device,
                dtype=squared_error.dtype,
            )
            if channel_weights.ndim != 1 or channel_weights.shape[0] != squared_error.shape[1]:
                raise RuntimeError(
                    f"channel_weights shape {tuple(channel_weights.shape)} does not match "
                    f"model channel count {squared_error.shape[1]}."
                )
            channel_weights = channel_weights.view(
                1,
                channel_weights.shape[0],
                *([1] * (squared_error.ndim - 2)),
            )
            loss = mean_flat(squared_error * channel_weights)
        else:
            loss = unweighted_loss
        return {
            "loss": loss,
            "mse": unweighted_loss,
            "weighted_mse": loss,
            "model_output": model_output,
            "x_t": x_t,
            "t_cont": t_cont,
        }

    @torch.no_grad()
    def p_sample_loop(
        self,
        model,
        shape,
        noise=None,
        clip_denoised=False,
        model_kwargs=None,
        device=None,
        progress=False,
        sampling_steps=None,
        solver="euler",
        **unused_kwargs,
    ):
        if model_kwargs is None:
            model_kwargs = {}
        if device is None:
            device = next(model.parameters()).device

        x = noise if noise is not None else torch.randn(*shape, device=device)
        steps = sampling_steps or self.sampling_steps
        times = torch.linspace(0.0, 1.0, steps + 1, device=device)
        iterator = range(steps)

        if progress:
            from tqdm.auto import tqdm

            iterator = tqdm(iterator)

        for i in iterator:
            t_cont = times[i].expand(shape[0])
            dt = times[i + 1] - times[i]
            velocity = model(x, self._model_t(t_cont), **model_kwargs)
            if velocity.shape[1] == x.shape[1] * 2:
                velocity, _ = torch.split(velocity, x.shape[1], dim=1)
            if solver == "euler":
                x = x + dt * velocity
            elif solver == "heun":
                x_euler = x + dt * velocity
                t_next = times[i + 1].expand(shape[0])
                velocity_next = model(x_euler, self._model_t(t_next), **model_kwargs)
                if velocity_next.shape[1] == x.shape[1] * 2:
                    velocity_next, _ = torch.split(velocity_next, x.shape[1], dim=1)
                x = x + 0.5 * dt * (velocity + velocity_next)
            else:
                raise ValueError(f"Unsupported flow sampling solver: {solver}")

        if clip_denoised:
            x = x.clamp(-1, 1)
        return x


def create_flow_matching(num_timesteps=1000, sampling_steps=50):
    return FlowMatching(num_timesteps=num_timesteps, sampling_steps=sampling_steps)
