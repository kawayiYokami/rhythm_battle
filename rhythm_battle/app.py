"""Rhythm Battle app: after entering the rhythm mini-game screen, keep capturing frames,
recognise the beat and press the key automatically."""

from __future__ import annotations

from typing import TYPE_CHECKING

from one_dragon.base.operation.operation_edge import node_from
from one_dragon.base.operation.operation_node import operation_node
from one_dragon.base.operation.operation_round_result import OperationRoundResult
from one_dragon.utils.log_utils import log
from zzz_od.application.zzz_application import ZApplication

from . import const
from .config import RhythmBattleConfig
from .engine import RhythmBattleEngine

if TYPE_CHECKING:
    from one_dragon.base.operation.operation_base import OperationResult
    from zzz_od.context.zzz_context import ZContext


class RhythmBattleApp(ZApplication):

    def __init__(self, ctx: ZContext, config: RhythmBattleConfig) -> None:
        ZApplication.__init__(self, ctx=ctx, app_id=const.APP_ID, op_name=const.APP_NAME)
        self.config: RhythmBattleConfig = config
        self.engine: RhythmBattleEngine = RhythmBattleEngine(ctx, config)

    @operation_node(name='start_recognition', is_start_node=True, screenshot_before_round=False)
    def start_assistant(self) -> OperationRoundResult:
        try:
            self.ctx.controller.enable_foreground_mode()
            self.ctx.controller.enable_keyboard()
            self.ctx.controller.active_window()
            self.engine.start()
        except Exception:
            log.error('Rhythm Battle: initialisation failed', exc_info=True)
            self.engine.stop()
            return self.round_fail(status='initialisation failed')
        return self.round_success(status='beat recognition started')

    @node_from(from_name='start_recognition')
    @operation_node(name='recognize_beat', mute=True)
    def run_rhythm_loop(self) -> OperationRoundResult:
        self.engine.submit_frame(self.last_screenshot)
        return self.round_wait(wait_round_time=self.config.frame_interval_sec)

    def handle_pause(self) -> None:
        self.engine.pause()

    def handle_resume(self) -> None:
        self.ctx.controller.enable_foreground_mode()
        self.ctx.controller.enable_keyboard()
        ZApplication.handle_resume(self)
        self.engine.resume()

    def after_operation_done(self, result: OperationResult) -> None:
        self.engine.stop()
        ZApplication.after_operation_done(self, result)
