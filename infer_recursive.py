import os
import cv2
import argparse
import torch
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm
from pathlib import Path

from ddcolor_model import DDColor


class ImageColorizationPipeline:
    def __init__(self, model_path, input_size=256, model_size='large', use_original_size=False):
        self.input_size = input_size
        self.use_original_size = use_original_size
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.encoder_name = 'convnext-t' if model_size == 'tiny' else 'convnext-l'
        self.decoder_type = 'MultiScaleColorDecoder'

        # Model is initialized with a base size, but can process different sizes
        self.model = DDColor(
            encoder_name=self.encoder_name,
            decoder_name=self.decoder_type,
            input_size=[self.input_size, self.input_size],
            num_output_channels=2,
            last_norm='Spectral',
            do_normalize=False,
            num_queries=100,
            num_scales=3,
            dec_layers=9,
        ).to(self.device)

        # Load model weights
        self.model.load_state_dict(
            torch.load(model_path, map_location='cpu')['params'],
            strict=False
        )
        self.model.eval()

    def _get_valid_size(self, height, width, divisor=32):
        """
        Ensure dimensions are divisible by divisor for the model.
        ConvNeXt typically needs dimensions divisible by 32.
        """
        new_h = (height // divisor) * divisor
        new_w = (width // divisor) * divisor
        # Ensure minimum size
        new_h = max(new_h, divisor)
        new_w = max(new_w, divisor)
        return new_h, new_w

    @torch.no_grad()
    def process(self, img):
        height, width = img.shape[:2]

        img = (img / 255.0).astype(np.float32)
        orig_l = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)[:, :, :1]  # (h, w, 1)

        # Determine processing size
        if self.use_original_size:
            # Use original image dimensions (adjusted to be divisible by 32)
            process_h, process_w = self._get_valid_size(height, width)
            img_resized = cv2.resize(img, (process_w, process_h))
        else:
            # Use fixed input_size
            process_h, process_w = self.input_size, self.input_size
            img_resized = cv2.resize(img, (process_w, process_h))

        # Convert to grayscale
        img_l = cv2.cvtColor(img_resized, cv2.COLOR_BGR2Lab)[:, :, :1]
        img_gray_lab = np.concatenate((img_l, np.zeros_like(img_l), np.zeros_like(img_l)), axis=-1)
        img_gray_rgb = cv2.cvtColor(img_gray_lab, cv2.COLOR_LAB2RGB)

        tensor_gray_rgb = torch.from_numpy(img_gray_rgb.transpose((2, 0, 1))).float().unsqueeze(0).to(self.device)
        output_ab = self.model(tensor_gray_rgb).cpu()  # (1, 2, process_h, process_w)

        # Resize output back to original dimensions
        output_ab_resized = F.interpolate(output_ab, size=(height, width))[0].float().numpy().transpose(1, 2, 0)
        output_lab = np.concatenate((orig_l, output_ab_resized), axis=-1)
        output_bgr = cv2.cvtColor(output_lab, cv2.COLOR_LAB2BGR)

        output_img = (output_bgr * 255.0).round().astype(np.uint8)
        return output_img


def get_image_files(input_path, extensions=None):
    """
    Recursively find all image files in the input directory.
    Returns a list of tuples: (absolute_path, relative_path)
    """
    if extensions is None:
        extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
    
    input_path = Path(input_path)
    image_files = []
    
    for file_path in input_path.rglob('*'):
        if file_path.is_file() and file_path.suffix.lower() in extensions:
            relative_path = file_path.relative_to(input_path)
            image_files.append((str(file_path), str(relative_path)))
    
    return image_files


def main():
    parser = argparse.ArgumentParser(description='Colorize images in nested folder structures')
    parser.add_argument('--model_path', type=str, default='modelscope/damo/cv_ddcolor_image-colorization/pytorch_model.pt', 
                        help='Path to the model weights')
    parser.add_argument('--input', type=str, required=True, 
                        help='Input folder (can contain subfolders)')
    parser.add_argument('--output', type=str, required=True, 
                        help='Output folder (will mirror input structure)')
    parser.add_argument('--input_size', type=int, default=512, 
                        help='Input size for the model (ignored if --use_original_size is set)')
    parser.add_argument('--model_size', type=str, default='large', 
                        help='DDColor model size (tiny or large)')
    parser.add_argument('--use_original_size', action='store_true',
                        help='Process images at their original resolution (slower but better quality)')
    parser.add_argument('--extensions', type=str, default='.jpg,.jpeg,.png,.bmp,.tiff,.tif,.webp',
                        help='Comma-separated list of image extensions to process')
    args = parser.parse_args()

    # Parse extensions
    extensions = {ext.strip() if ext.startswith('.') else f'.{ext.strip()}' 
                  for ext in args.extensions.split(',')}

    print(f'Input folder: {args.input}')
    print(f'Output folder: {args.output}')
    print(f'Processing mode: {"Original size" if args.use_original_size else f"Fixed size ({args.input_size}x{args.input_size})"}')
    print(f'Processing extensions: {extensions}')
    
    # Find all image files recursively
    image_files = get_image_files(args.input, extensions)
    
    if len(image_files) == 0:
        print(f"No images found in {args.input} with extensions {extensions}")
        return
    
    print(f'Found {len(image_files)} images to process')
    
    # Initialize colorizer
    colorizer = ImageColorizationPipeline(
        model_path=args.model_path, 
        input_size=args.input_size, 
        model_size=args.model_size,
        use_original_size=args.use_original_size
    )

    # Process each image
    for img_abs_path, img_rel_path in tqdm(image_files, desc='Colorizing images'):
        try:
            # Read image
            img = cv2.imread(img_abs_path)
            if img is None:
                print(f"\nFailed to read {img_abs_path}")
                continue
            
            # Colorize
            image_out = colorizer.process(img)
            
            # Create output path maintaining folder structure
            output_path = Path(args.output) / img_rel_path
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Save colorized image
            cv2.imwrite(str(output_path), image_out)
            
        except Exception as e:
            print(f"\nError processing {img_abs_path}: {str(e)}")
            continue
    
    print(f'\nColorization complete! Results saved to {args.output}')


if __name__ == '__main__':
    main()
