# coding:utf-8
from enum import Enum
from pathlib import Path

from qfluentwidgets import (qconfig, QConfig, ConfigItem, OptionsConfigItem, BoolValidator,
                            OptionsValidator, RangeConfigItem, RangeValidator,
                            EnumSerializer)


class BoardBackgroundColorEnum(Enum):
    """ Board background enumeration class """

    PoliteRumors = "PoliteRumors"
    SpringWarmth = "SpringWarmth"
    SunnyMorning = "SunnyMorning"
    MorpheusDen = "MorpheusDen"
    EternalConstance = "EternalConstance"

    @classmethod
    def values(cls):
        return [q.value for q in cls]


class BoardGridColorEnum(Enum):
    SaintPetersburg = "SaintPetersburg"
    HeavyRain = "HeavyRain"
    MidnightBloom = "MidnightBloom"
    ViciousStance = "ViciousStance"

    @classmethod
    def values(cls):
        return [q.value for q in cls]


class Config(QConfig):
    enableAcrylicBackground = ConfigItem(
        "MainWindow", "EnableAcrylicBackground", False, BoolValidator())

    boardBackground = OptionsConfigItem(
        "Board", "BackgroundColor", BoardBackgroundColorEnum.SunnyMorning, OptionsValidator(BoardBackgroundColorEnum),
        EnumSerializer(BoardBackgroundColorEnum))
    boardBackgroundAlpha = RangeConfigItem(
        "Board", "BackgroundAlpha", 20, RangeValidator(0, 100)
    )
    boardGridColor = OptionsConfigItem(
        "Board", "GridColor", BoardGridColorEnum.ViciousStance, OptionsValidator(BoardGridColorEnum),
        EnumSerializer(BoardGridColorEnum))
    boardGridAlpha = RangeConfigItem(
        "Board", "GridAlpha", 20, RangeValidator(0, 100)
    )
    showCoordinate = ConfigItem(
        "Board", "ShowCoordinate", True, BoolValidator()
    )


cfg = Config()
# Read legacy appearance preferences once without overwriting the old file.
settings = Path("config/expert.json")
qconfig.load(settings if settings.exists() else Path("config/config.json"), cfg)
cfg.file = settings
