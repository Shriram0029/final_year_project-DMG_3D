import torch, time
from datasets.wildlife_dataset import load_classes, WildlifeClipDataset
from models.dmg3d.motion_engine import MotionHistoryEngine
from models.dmg3d.dmg3d_model import DMG3DModel

device = 'cuda'
classes = load_classes('data/splits')
ds = WildlifeClipDataset('data/splits/test.txt', classes=classes, clip_len=16, frame_size=112)
clip, _ = ds[0]
batch = clip.unsqueeze(0).to(device)

engine = MotionHistoryEngine(alpha=0.9).to(device)
model = DMG3DModel(num_classes=len(classes), base_channels=32, tile_size=8).to(device)
model.eval()

torch.cuda.synchronize()
for name, fn in [
    ('motion_engine only', lambda: engine(batch)),
    ('full dmg3d model', lambda: model(batch)),
]:
    with torch.no_grad():
        for _ in range(3): fn()  # warmup
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(20): fn()
        torch.cuda.synchronize()
    print(f'{name}: {(time.time()-t0)/20*1000:.3f} ms')