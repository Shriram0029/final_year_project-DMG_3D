import torch, time
from datasets.wildlife_dataset import load_classes, WildlifeClipDataset
from models.dmg3d.motion_engine import MotionHistoryEngine
from models.dmg3d.adaptive_gate import AdaptiveGate
from models.dmg3d.idle_bypass import IdleBypass
from models.dmg3d.dmg3d_model import DMG3DModel

device = 'cuda'
classes = load_classes('data/splits')
ds = WildlifeClipDataset('data/splits/test.txt', classes=classes, clip_len=16, frame_size=112)
clip, _ = ds[0]
batch = clip.unsqueeze(0).to(device)

model = DMG3DModel(num_classes=len(classes), base_channels=32, tile_size=8).to(device)
model.eval()

def time_fn(name, fn, n=30):
    with torch.no_grad():
        for _ in range(5): fn()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n): fn()
        torch.cuda.synchronize()
    print(f'{name}: {(time.time()-t0)/n*1000:.3f} ms')

with torch.no_grad():
    _, H = model.motion_engine(batch)
    stem_out = model.stem(batch)
    mask_input = torch.nn.functional.interpolate(H, size=stem_out.shape[2:], mode="nearest")

time_fn('motion_engine', lambda: model.motion_engine(batch))
time_fn('stem', lambda: model.stem(batch))
time_fn('adaptive_gate', lambda: model.adaptive_gate(mask_input))
mask, _ = model.adaptive_gate(mask_input)
time_fn('convblock1 (sparse)', lambda: model.convblock1(stem_out, mask))
time_fn('full model', lambda: model(batch))