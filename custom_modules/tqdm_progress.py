import os.path as osp
from typing import Optional

from mmengine.hooks import Hook
from mmengine.runner import Runner
from mmdet.registry import HOOKS
from tqdm.auto import tqdm


@HOOKS.register_module()
class TqdmProgressHook(Hook):
    def __init__(self,
                 mininterval: float = 1.0,
                 leave: bool = True) -> None:
        self.mininterval = mininterval
        self.leave = leave
        self._progress_bar = None

    def before_train(self, runner: Runner) -> None:
        if getattr(runner, 'rank', 0) != 0 or self._progress_bar is not None:
            return

        total = getattr(runner, 'max_iters', None)
        if total is None:
            return

        self._progress_bar = tqdm(
            total=total,
            initial=getattr(runner, 'iter', 0),
            desc=self._make_desc(runner),
            dynamic_ncols=True,
            unit='iter',
            mininterval=self.mininterval,
            leave=self.leave)
        self._sync_postfix(runner)

    def after_train_iter(self,
                         runner: Runner,
                         batch_idx: int,
                         data_batch: Optional[dict] = None,
                         outputs: Optional[dict] = None) -> None:
        if self._progress_bar is None:
            return

        current_iter = getattr(runner, 'iter', 0) + 1
        delta = current_iter - self._progress_bar.n
        if delta > 0:
            self._progress_bar.update(delta)
        self._sync_postfix(runner)

    def after_train_epoch(self, runner: Runner) -> None:
        self._sync_postfix(runner)

    def after_val(self, runner: Runner) -> None:
        if self._progress_bar is not None:
            self._progress_bar.refresh()

    def after_train(self, runner: Runner) -> None:
        self._close()

    def after_run(self, runner: Runner) -> None:
        self._close()

    def _make_desc(self, runner: Runner) -> str:
        cfg_name = getattr(getattr(runner, 'cfg', None), 'filename', '')
        if cfg_name:
            return osp.splitext(osp.basename(cfg_name))[0]
        return 'train'

    def _sync_postfix(self, runner: Runner) -> None:
        if self._progress_bar is None:
            return

        self._progress_bar.set_postfix_str(
            self._build_postfix(runner), refresh=False)
        self._progress_bar.refresh()

    def _close(self) -> None:
        if self._progress_bar is not None:
            self._progress_bar.close()
            self._progress_bar = None

    def _build_postfix(self, runner: Runner) -> str:
        if self._progress_bar is None:
            return ''

        if self._is_iter_based(runner):
            current_iter = self._progress_bar.n
            total_iters = self._progress_bar.total
            parts = [f'iter {current_iter}/{total_iters}']

            val_interval = self._get_val_interval(runner)
            if val_interval:
                remaining = val_interval - (current_iter % val_interval)
                if current_iter >= total_iters:
                    remaining = 0
                parts.append(f'next val {remaining} it')

            return ' | '.join(parts)

        max_epochs = getattr(runner, 'max_epochs', None)
        if max_epochs:
            epoch = getattr(runner, 'epoch', 0) + 1
            return f'epoch {epoch}/{max_epochs}'
        return ''

    def _is_iter_based(self, runner: Runner) -> bool:
        train_cfg = getattr(getattr(runner, 'cfg', None), 'train_cfg', None)
        loop_type = getattr(train_cfg, 'type', None)
        return loop_type == 'IterBasedTrainLoop'

    def _get_val_interval(self, runner: Runner) -> Optional[int]:
        if getattr(runner, 'val_loop', None) is None:
            return None

        train_cfg = getattr(getattr(runner, 'cfg', None), 'train_cfg', None)
        if getattr(getattr(runner, 'cfg', None), 'val_cfg', None) is None:
            return None

        val_interval = getattr(train_cfg, 'val_interval', None)
        if isinstance(val_interval, int) and val_interval > 0:
            return val_interval
        return None
