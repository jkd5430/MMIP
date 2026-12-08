"""Which functions each homework's agent can see.

hw1  5 general functions                         (作業一)
hw2  5 + 3 image functions = 8                   (作業二 基礎：8 個 Function 完成 Image Stitching)
hw2f + fetch_image = 9                           (作業二 基礎：第九個，取得照片)
all  + text_to_speech, speech_to_text = 11       (作業二 進階：第十、十一個)
hw3  11 functions + 2 Agent Skills (3 skill tools) + write_and_run_code
"""
from . import skills as sk
from . import tools_general, tools_image, tools_speech
from .registry import Registry

_ALL = None


def all_tools():
    global _ALL
    if _ALL is None:
        _ALL = Registry(tools_general.tools() + tools_image.tools() + tools_speech.tools())
    return _ALL


SETS = {
    'hw1': ['get_current_time', 'get_weather', 'search_wikipedia', 'calculator', 'convert_currency'],
    'hw2': ['get_current_time', 'get_weather', 'search_wikipedia', 'calculator', 'convert_currency',
            'detect_features', 'match_images', 'stitch_images'],
}
SETS['hw2f'] = SETS['hw2'] + ['fetch_image']
SETS['all'] = SETS['hw2f'] + ['text_to_speech', 'speech_to_text']


def get(name):
    if name == 'hw3':
        return Registry(list(all_tools().tools.values()) + sk.tools())
    return all_tools().subset(SETS[name])
