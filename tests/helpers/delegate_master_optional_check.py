"""CPU-only check of the collect-only master prompt against real ComfyUI nodes."""
import asyncio

import comfy_compat
import importlib
from pathlib import Path
import sys
import tempfile
import types
import wave

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, sys.argv[1])
import comfy.cli_args
comfy.cli_args.args.cpu = True
comfy.cli_args.args.disable_assets = True
import execution
import folder_paths
import nodes
import torch

PKG = '_delegate_optional_probe'
for name, path in [(PKG, ROOT), (PKG + '.utils', ROOT / 'utils'), (PKG + '.api', ROOT / 'api'),
                   (PKG + '.api.orchestration', ROOT / 'api' / 'orchestration')]:
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module
sys.modules[PKG + '.utils.logging'] = types.SimpleNamespace(debug_log=lambda *a: None, log=lambda *a: None)
pt = importlib.import_module(PKG + '.api.orchestration.prompt_transform')

VIDEOS = []


class Passthrough:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'images': ('IMAGE',)}}
    RETURN_TYPES = ('IMAGE',)
    FUNCTION = 'run'
    def run(self, images):
        return (images,)


class Empty:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'height': ('INT',), 'width': ('INT',), 'channels': ('INT',)}}
    RETURN_TYPES = ('IMAGE',)
    FUNCTION = 'run'
    def run(self, height, width, channels):
        return (torch.zeros(2, height, width, channels),)


class CaptureVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'video': ('VIDEO',)}}
    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = 'run'
    def run(self, video):
        VIDEOS.append(video.get_components())
        return ()


def node(class_type, **inputs):
    return {'class_type': class_type, 'inputs': inputs}


def graph(audio_source, **extra):
    return {
        '1': node('EmptyImage', width=64, height=64, batch_size=2, color=0),
        '2': node('DistributedCollector', images=['1', 0]),
        '4': node('CreateVideo', images=['2', 0], audio=[audio_source, 0], fps=8.0),
        '5': node('CaptureVideo', video=['4', 0]),
        **extra,
    }


async def main(input_dir):
    await nodes.init_builtin_extra_nodes()
    nodes.NODE_CLASS_MAPPINGS.update(DistributedCollector=Passthrough, DistributedEmptyImage=Empty,
                                     CaptureVideo=CaptureVideo)
    folder_paths.set_input_directory(input_dir)
    with wave.open(str(Path(input_dir) / 'tone.wav'), 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b'\x10\x00' * 1600)

    prompt = pt.prepare_delegate_master_prompt(graph('3', **{'3': node('LoadAudio', audio='tone.wav')}), ['2'])
    assert '1' not in prompt, 'the master must not run what comes before the Collector'
    valid = await execution.validate_prompt('p', prompt, None)
    assert valid[0], valid
    server = types.SimpleNamespace(client_id=None, last_node_id=None, last_prompt_id=None,
                                   send_sync=lambda *a, **k: None)
    executor = comfy_compat.results(execution.PromptExecutor(
        server, cache_args={'lru': 0, 'ram': 0, 'ram_inactive': 0}))
    with torch.inference_mode():
        await executor.execute_async(prompt, 'p', {}, valid[2])
    assert executor.success, executor.status_messages
    assert VIDEOS[0].audio is not None, 'the video lost its audio'

    sampled = {
        '10': node('CheckpointLoaderSimple', ckpt_name='x.safetensors'),
        '11': node('BasicGuider', model=['10', 0], conditioning=['12', 0]),
        '12': node('CLIPTextEncode', clip=['10', 1], text='a'),
        '13': node('SamplerCustomAdvanced', noise=['14', 0], guider=['11', 0], sampler=['15', 0],
                   sigmas=['16', 0], latent_image=['17', 0]),
        '14': node('RandomNoise', noise_seed=1),
        '15': node('KSamplerSelect', sampler_name='euler'),
        '16': node('BasicScheduler', model=['10', 0], scheduler='simple', steps=1, denoise=1.0),
        '17': node('EmptyLatentAudio', seconds=1.0, batch_size=1),
        '3': node('VAEDecodeAudio', samples=['13', 0], vae=['10', 2]),
    }
    try:
        pt.prepare_delegate_master_prompt(graph('3', **sampled), ['2'])
    except pt.DelegateMasterPromptError as exc:
        assert 'SamplerCustomAdvanced (node 13)' in str(exc), exc
    else:
        raise AssertionError('a sampler was accepted on an orchestrator-only master')
    print('DELEGATE_OPTIONAL_INPUTS_OK')


with tempfile.TemporaryDirectory() as folder:
    asyncio.run(main(folder))
