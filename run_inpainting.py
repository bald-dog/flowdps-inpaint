"""Run FlowDPS inpainting with random rectangular mask (20%-30% area coverage)."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torchvision.utils import save_image
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

from util import set_seed, get_img_list, process_text
from sd3_sampler import get_solver
from functions.degradation import get_degradation
from munch import munchify

@torch.no_grad
def precompute(args, prompts, solver):
    prompt_emb_set, pooled_emb_set = [], []
    num_samples = args.num_samples if args.num_samples > 0 else len(prompts)
    for prompt in prompts[:num_samples]:
        prompt_emb, pooled_emb = solver.encode_prompt(prompt, batch_size=1)
        prompt_emb_set.append(prompt_emb)
        pooled_emb_set.append(pooled_emb)
    return prompt_emb_set, pooled_emb_set

def run(args):
    solver = get_solver(args.method)
    prompts = process_text(prompt=args.prompt, prompt_file=args.prompt_file)

    solver.text_enc_1.to('cuda')
    solver.text_enc_2.to('cuda')
    solver.text_enc_3.to('cuda')

    if args.efficient_memory:
        with torch.no_grad():
            prompt_emb_set, pooled_emb_set = precompute(args, prompts, solver)
            null_emb, null_pooled_emb = solver.encode_prompt([''], batch_size=1)
        del solver.text_enc_1, solver.text_enc_2, solver.text_enc_3
        torch.cuda.empty_cache()
        prompt_embs = [[x, y] for x, y in zip(prompt_emb_set, pooled_emb_set)]
        null_embs = [null_emb, null_pooled_emb]
    else:
        prompt_embs = [[None, None]] * len(prompts)
        null_embs = [None, None]

    print("Prompts processed.")
    solver.vae.to('cuda')
    solver.transformer.to('cuda')

    # Problem setup
    deg_config = munchify({
        'channels': 3,
        'image_size': args.img_size,
        'deg_scale': args.deg_scale,
    })
    operator = get_degradation(args.task, deg_config, solver.transformer.device)

    # Load image
    tf = transforms.Compose([
        transforms.Resize(args.img_size),
        transforms.CenterCrop(args.img_size),
        transforms.ToTensor(),
    ])

    pbar = tqdm(get_img_list(args.img_path), desc="Solving")
    for i, path in enumerate(pbar):
        img = tf(Image.open(path).convert('RGB'))
        img = img.unsqueeze(0).to(solver.vae.device)
        img = img * 2 - 1  # [0,1] -> [-1,1]

        y = operator.A(img)
        y = y + 0.03 * torch.randn_like(y)

        out = solver.sample(
            measurement=y,
            operator=operator,
            prompts=prompts[i] if len(prompts) > 1 else prompts[0],
            NFE=args.NFE,
            img_shape=(args.img_size, args.img_size),
            cfg_scale=args.cfg_scale,
            step_size=args.step_size,
            task=args.task,
            prompt_emb=prompt_embs[i] if len(prompt_embs) > 1 else prompt_embs[0],
            null_emb=null_embs,
        )

        # Save: input (masked), reconstruction, label (original), mask visualization
        args.workdir.joinpath('input').mkdir(parents=True, exist_ok=True)
        args.workdir.joinpath('recon').mkdir(parents=True, exist_ok=True)
        args.workdir.joinpath('label').mkdir(parents=True, exist_ok=True)

        save_image(operator.At(y).reshape(img.shape),
                   args.workdir / f'input/{str(i).zfill(4)}.png',
                   normalize=True)
        save_image(out,
                   args.workdir / f'recon/{str(i).zfill(4)}.png',
                   normalize=True)
        save_image(img,
                   args.workdir / f'label/{str(i).zfill(4)}.png',
                   normalize=True)

        # Hard consistency composite: M⊙original + (1−M)⊙reconstruction
        # mask_2d: 1=kept (visible), 0=masked (hole)
        # Kept regions → original, Masked regions → reconstruction
        mask = operator.mask_2d  # [H, W], 1=kept, 0=masked
        mask_3c = mask.unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1).float()  # [1, 3, H, W]
        composite = mask_3c * img + (1 - mask_3c) * out
        save_image(composite, args.workdir / f'composite/{str(i).zfill(4)}.png', normalize=True)

        # Mask visualization
        save_image(mask_3c, args.workdir / 'mask_visualization.png')

        print(f"\nSaved to {args.workdir}/")
        print("  input/    - masked measurement (model input)")
        print("  recon/    - FlowDPS reconstruction")
        print("  label/    - original image")
        print("  composite/ - hard consistency: original in visible + recon in masked")
        print("  mask_visualization.png - binary mask (white=kept, black=masked)")

        if (i + 1) == args.num_samples:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FlowDPS Inpainting with Random Rect Mask")
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--NFE', type=int, default=28)
    parser.add_argument('--cfg_scale', type=float, default=2.0)
    parser.add_argument('--img_size', type=int, default=768)
    parser.add_argument('--workdir', type=Path, default=Path('workdir_inpainting'))
    parser.add_argument('--img_path', type=Path, default=Path('samples/afhq_example.jpg'))
    parser.add_argument('--prompt', type=str, default='a photo of a closed face of a dog')
    parser.add_argument('--prompt_file', type=str, default=None)
    parser.add_argument('--num_samples', type=int, default=-1)
    parser.add_argument('--task', type=str, default='inpainting_random_rect')
    parser.add_argument('--method', type=str, default='flowdps')
    parser.add_argument('--deg_scale', type=int, default=1)
    parser.add_argument('--step_size', type=float, default=15.0)
    parser.add_argument('--efficient_memory', default=False, action='store_true')
    args = parser.parse_args()

    set_seed(args.seed)
    args.workdir.joinpath('input').mkdir(parents=True, exist_ok=True)
    args.workdir.joinpath('recon').mkdir(parents=True, exist_ok=True)
    args.workdir.joinpath('label').mkdir(parents=True, exist_ok=True)
    args.workdir.joinpath('composite').mkdir(parents=True, exist_ok=True)

    run(args)
