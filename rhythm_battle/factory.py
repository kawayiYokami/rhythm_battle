"""Application factory for the Rhythm Battle auto-play plugin."""

from __future__ import annotations

from typing import TYPE_CHECKING

from one_dragon.base.operation.application.application_factory import ApplicationFactory

from . import const
from .app import RhythmBattleApp
from .config import RhythmBattleConfig

if TYPE_CHECKING:
    from zzz_od.context.zzz_context import ZContext


class RhythmBattleFactory(ApplicationFactory):

    def __init__(self, ctx: ZContext) -> None:
        ApplicationFactory.__init__(self, const)
        self.ctx: ZContext = ctx

    def create_application(self, instance_idx: int, group_id: str) -> RhythmBattleApp:
        return RhythmBattleApp(self.ctx, self.get_config(instance_idx, group_id))

    def create_config(self, instance_idx: int, group_id: str) -> RhythmBattleConfig:
        return RhythmBattleConfig(instance_idx, group_id)
