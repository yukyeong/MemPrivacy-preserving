import ast
import glob
import json
import logging
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from multiprocessing import Value

import braceexpand
import numpy as np
import pandas as pd
import torch
import torchvision.datasets as datasets
import webdataset as wds
from PIL import Image
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler, IterableDataset, get_worker_info
from torch.utils.data.distributed import DistributedSampler
from webdataset.filters import _shuffle
from webdataset.tariterators import base_plus_ext, url_opener, tar_file_expander, valid_sample

try:
    import horovod.torch as hvd
except ImportError:
    hvd = None

from open_clip import tokenize

class CsvDataset(Dataset):
    def __init__(self, input_filename, transforms, img_key, caption_key, sep="\t"):
        logging.debug(f'Loading csv data from {input_filename}.')
        df = pd.read_csv(input_filename)
        self.images = df[img_key].tolist()
        self.captions = df[caption_key].tolist()
        self.transforms = transforms
        logging.debug('Done loading data.')
               
    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):

        images = self.transforms(Image.open(str(self.images[idx])))
        texts = tokenize([str(self.captions[idx])])[0]
        
        return images, texts


class SharedEpoch:
    def __init__(self, epoch: int = 0):
        self.shared_epoch = Value('i', epoch)

    def set_value(self, epoch):
        self.shared_epoch.value = epoch

    def get_value(self):
        return self.shared_epoch.value


@dataclass
class DataInfo:
    dataloader: DataLoader
    sampler: DistributedSampler = None
    shared_epoch: SharedEpoch = None

    def set_epoch(self, epoch):
        if self.shared_epoch is not None:
            self.shared_epoch.set_value(epoch)
        if self.sampler is not None and isinstance(self.sampler, DistributedSampler):
            self.sampler.set_epoch(epoch)


def preprocess_txt(text):
    return str(text) # return tokenize([str(text)])[0]

def preprocess_img_url(image):
    return image 

def get_dataset_size(shards):
    # Handle file lists (list of paths)
    if isinstance(shards, (list, tuple)):
        shards_list = [os.path.abspath(s) if not os.path.isabs(s) else s for s in shards]
        num_shards = len(shards_list)
        # Estimate samples per shard (default: 10000, can be overridden)
        # For CC3M, each tar typically contains ~10000 samples
        samples_per_shard = 10000
        num_samples = num_shards * samples_per_shard
        logging.info(f"Dataset size: {num_samples} samples estimated from {num_shards} shards")
        return num_samples, num_shards
    
    # Handle glob patterns (e.g., *.tar)
    if isinstance(shards, str) and ('*' in shards or '?' in shards):
        # Use absolute path for glob to ensure correct matching
        abs_shards = os.path.abspath(shards) if not os.path.isabs(shards) else shards
        shards_list = glob.glob(abs_shards)
        if not shards_list:
            # If glob doesn't match, try braceexpand as fallback
            try:
                shards_list = list(braceexpand.braceexpand(shards))
                # Convert to absolute paths
                shards_list = [os.path.abspath(s) if not os.path.isabs(s) else s for s in shards_list]
            except Exception as e:
                logging.warning(f"Brace expansion failed for {shards}: {e}")
                shards_list = []
    else:
        try:
            shards_list = list(braceexpand.braceexpand(shards))
            # Convert to absolute paths
            shards_list = [os.path.abspath(s) if not os.path.isabs(s) else s for s in shards_list]
        except Exception as e:
            logging.warning(f"Brace expansion failed for {shards}: {e}")
            # Fallback: treat as single file/directory
            if os.path.exists(shards):
                shards_list = [os.path.abspath(shards) if not os.path.isabs(shards) else shards]
            else:
                shards_list = []
    
    # Debug output
    if not shards_list:
        logging.warning(f"No shards found for pattern: {shards}")
    else:
        logging.info(f"Found {len(shards_list)} shards for pattern: {shards}")
    
    # Get directory path (handle glob patterns)
    if '*' in shards or '?' in shards:
        # For glob patterns, extract directory from the pattern
        dir_path = os.path.dirname(shards.replace('*', '').replace('?', ''))
    else:
        dir_path = os.path.dirname(shards)
    sizes_filename = os.path.join(dir_path, 'sizes.json')
    len_filename = os.path.join(dir_path, '__len__')
    if os.path.exists(sizes_filename):
        sizes = json.load(open(sizes_filename, 'r'))
        total_size = sum([int(sizes[os.path.basename(shard)]) for shard in shards_list])
    elif os.path.exists(len_filename):
        # FIXME this used to be eval(open(...)) but that seemed rather unsafe
        total_size = ast.literal_eval(open(len_filename, 'r').read())
    else:
        total_size = None  # num samples undefined
        # some common dataset sizes (at time of authors last download)
        # CC3M (train): 2905954
        # CC12M: 10968539
        # LAION-400M: 407332084
        # LAION-2B (english): 2170337258
    num_shards = len(shards_list)
    
    return total_size, num_shards


def get_imagenet(args, preprocess_fns, split):
    assert split in ["train", "val", "v2"]
    is_train = split == "train"
    preprocess_train, preprocess_val = preprocess_fns

    if split == "v2":
        if not hasattr(args, "imagenet_v2") or args.imagenet_v2 is None:
            raise ValueError("imagenet_v2 path is required for ImageNet v2 split")
        from imagenetv2_pytorch import ImageNetV2Dataset
        dataset = ImageNetV2Dataset(location=args.imagenet_v2, transform=preprocess_val)
    else:
        if is_train:
            if not hasattr(args, "imagenet_train") or args.imagenet_train is None:
                raise ValueError("imagenet_train path is required for ImageNet train split")
            data_path = args.imagenet_train
            preprocess_fn = preprocess_train
        else:
            if not hasattr(args, "imagenet_val") or args.imagenet_val is None:
                raise ValueError("imagenet_val path is required for ImageNet val split")
            data_path = args.imagenet_val
            preprocess_fn = preprocess_val
        assert data_path

        dataset = datasets.ImageFolder(data_path, transform=preprocess_fn)

    if is_train:
        idxs = np.zeros(len(dataset.targets))
        target_array = np.array(dataset.targets)
        k = 50
        for c in range(1000):
            m = target_array == c
            n = len(idxs[m])
            arr = np.zeros(n)
            arr[:k] = 1
            np.random.shuffle(arr)
            idxs[m] = arr

        idxs = idxs.astype('int')
        sampler = SubsetRandomSampler(np.where(idxs)[0])
    else:
        sampler = None

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
        sampler=sampler,
    )

    return DataInfo(dataloader=dataloader, sampler=sampler)


def count_samples(dataloader):
    os.environ["WDS_EPOCH"] = "0"
    n_elements, n_batches = 0, 0
    for images, texts in dataloader:
        n_batches += 1
        n_elements += len(images)
        assert len(images) == len(texts)
    return n_elements, n_batches


def filter_no_caption_or_no_image(sample):
    # For CC3M: allow samples with jpg/png even without txt (we'll add caption from captions.json)
    return ('png' in sample or 'jpg' in sample)


def log_and_continue(exn):
    """Call in an exception handler to ignore any exception, isssue a warning, and continue."""
    logging.warning(f'Handling webdataset error ({repr(exn)}). Ignoring.')
    return True


# Global cache for CC3M captions
_cc3m_captions_cache = None
_cc3m_captions_dir = None

def load_cc3m_captions(captions_dir):
    """Load all CC3M captions.json files into a dictionary.
    
    Args:
        captions_dir: Directory containing *_captions.json files
        
    Returns:
        Dictionary mapping image_id (str) to caption (str)
    """
    global _cc3m_captions_cache, _cc3m_captions_dir
    
    # Use cache if already loaded for the same directory
    if _cc3m_captions_cache is not None and _cc3m_captions_dir == captions_dir:
        return _cc3m_captions_cache
    
    captions_dict = {}
    if captions_dir and os.path.isdir(captions_dir):
        # Find all *_captions.json files
        caption_files = glob.glob(os.path.join(captions_dir, "*_captions.json"))
        logging.info(f"Loading CC3M captions from {len(caption_files)} files in {captions_dir}")
        
        for caption_file in sorted(caption_files):
            try:
                with open(caption_file, 'r', encoding='utf-8') as f:
                    file_captions = json.load(f)
                    if isinstance(file_captions, dict):
                        captions_dict.update(file_captions)
                    else:
                        logging.warning(f"Unexpected format in {caption_file}, expected dict")
            except Exception as e:
                logging.warning(f"Failed to load {caption_file}: {e}")
        
        logging.info(f"Loaded {len(captions_dict)} captions from CC3M")
    
    _cc3m_captions_cache = captions_dict
    _cc3m_captions_dir = captions_dir
    return captions_dict


def add_cc3m_caption(sample):
    """Add caption from captions.json file to CC3M sample.
    
    For CC3M, the tar file contains images and json files, but captions are in separate
    *_captions.json files. This function extracts the image ID from the sample and looks up
    the caption from the loaded captions dictionary.
    
    Args:
        sample: WebDataset sample dict with keys like 'jpg', 'json', '__key__', '__url__'
        
    Returns:
        Sample dict with 'txt' key added if caption found
    """
    global _cc3m_captions_cache
    
    # If no captions loaded, return sample as-is
    if _cc3m_captions_cache is None or len(_cc3m_captions_cache) == 0:
        # Try to infer captions_dir from __url__ if available
        if '__url__' in sample:
            url = sample['__url__']
            if isinstance(url, str) and '/CC3M/' in url:
                captions_dir = os.path.dirname(url)
                load_cc3m_captions(captions_dir)
    
    # Extract image ID from sample
    image_id = None
    
    # Try to get image ID from __key__ (filename without extension)
    if '__key__' in sample:
        key = sample['__key__']
        if isinstance(key, str):
            # WebDataset __key__ might be like "000000028.jpg" or "000000028"
            # Extract the base name without extension
            import os
            base_name = os.path.splitext(key)[0]
            # Keep as is for lookup (e.g., "000000028")
            image_id = base_name
    
    # Try to get image ID from json file if available
    if image_id is None and 'json' in sample:
        try:
            json_data = sample['json']
            if isinstance(json_data, bytes):
                json_data = json.loads(json_data.decode('utf-8'))
            elif isinstance(json_data, str):
                json_data = json.loads(json_data)
            
            if isinstance(json_data, dict):
                # Try common keys for image ID
                for key in ['image_id', 'id', 'key', '__key__']:
                    if key in json_data:
                        image_id = str(json_data[key])
                        break
        except Exception as e:
            pass
    
    # Look up caption from captions dictionary
    if image_id and _cc3m_captions_cache and image_id in _cc3m_captions_cache:
        sample['txt'] = _cc3m_captions_cache[image_id]
        # Debug: Log successful caption lookup (only first few)
        if not hasattr(add_cc3m_caption, '_success_count'):
            add_cc3m_caption._success_count = 0
        add_cc3m_caption._success_count += 1
        if add_cc3m_caption._success_count <= 3:
            logging.info(f"CC3M caption found for image_id={image_id}, __key__={sample.get('__key__', 'N/A')}")
    elif 'txt' not in sample:
        # Fallback: use empty string if no caption found
        sample['txt'] = ''
        # Debug: Log missing captions (only first few to avoid spam)
        if not hasattr(add_cc3m_caption, '_debug_count'):
            add_cc3m_caption._debug_count = 0
        add_cc3m_caption._debug_count += 1
        if add_cc3m_caption._debug_count <= 5:
            logging.warning(f"CC3M caption not found for image_id={image_id}, __key__={sample.get('__key__', 'N/A')}, "
                         f"cache_size={len(_cc3m_captions_cache) if _cc3m_captions_cache else 0}, "
                         f"sample_keys={list(sample.keys())}")
    
    return sample


def group_by_keys_nothrow(data, keys=base_plus_ext, lcase=True, suffixes=None, handler=None):
    """Return function over iterator that groups key, value pairs into samples.

    :param keys: function that splits the key into key and extension (base_plus_ext)
    :param lcase: convert suffixes to lower case (Default value = True)
    """
    current_sample = None
    for filesample in data:
        assert isinstance(filesample, dict)
        
        # Handle missing keys gracefully - try alternative key names or skip
        if "fname" not in filesample or "data" not in filesample:
            # Try alternative key names that might be used by different webdataset versions
            fname = filesample.get("fname") or filesample.get("__key__") or filesample.get("key")
            value = filesample.get("data") or filesample.get("__data__")
            
            if fname is None or value is None:
                # Log the issue and skip this sample
                if handler:
                    handler(KeyError(f"Missing required keys in filesample. Available keys: {list(filesample.keys())}"))
                else:
                    logging.warning(f"group_by_keys_nothrow: Missing 'fname' or 'data' in filesample. "
                                  f"Available keys: {list(filesample.keys())}. Skipping sample.")
                continue
        else:
            fname, value = filesample["fname"], filesample["data"]
        
        prefix, suffix = keys(fname)
        if prefix is None:
            continue
        if lcase:
            suffix = suffix.lower()
        # FIXME webdataset version throws if suffix in current_sample, but we have a potential for
        #  this happening in the current LAION400m dataset if a tar ends with same prefix as the next
        #  begins, rare, but can happen since prefix aren't unique across tar files in that dataset
        if current_sample is None or prefix != current_sample["__key__"] or suffix in current_sample:
            if valid_sample(current_sample):
                yield current_sample
            current_sample = dict(__key__=prefix, __url__=filesample.get("__url__", ""))
            
        if suffixes is None or suffix in suffixes:
            current_sample[suffix] = value
    if valid_sample(current_sample):
        yield current_sample


def tarfile_to_samples_nothrow(src, handler=log_and_continue):
    # NOTE this is a re-impl of the webdataset impl with group_by_keys that doesn't throw
    streams = url_opener(src, handler=handler)
    files = tar_file_expander(streams, handler=handler)
    samples = group_by_keys_nothrow(files, handler=handler)
    return samples


def pytorch_worker_seed():
    """get dataloader worker seed from pytorch"""
    worker_info = get_worker_info()
    if worker_info is not None:
        # favour the seed already created for pytorch dataloader workers if it exists
        return worker_info.seed
    # fallback to wds rank based seed
    return wds.utils.pytorch_worker_seed()


_SHARD_SHUFFLE_SIZE = 2000
_SHARD_SHUFFLE_INITIAL = 500
_SAMPLE_SHUFFLE_SIZE = 5000
_SAMPLE_SHUFFLE_INITIAL = 1000

 
class detshuffle2(wds.PipelineStage): #
    def __init__(
            self,
            bufsize=1000,
            initial=100,
            seed=0,
            epoch=-1,
    ):
        self.bufsize = bufsize
        self.initial = initial
        self.seed = seed
        self.epoch = epoch

    def run(self, src):
        if isinstance(self.epoch, SharedEpoch):
            epoch = self.epoch.get_value()
        else:
            # NOTE: this is epoch tracking is problematic in a multiprocess (dataloader workers or train)
            # situation as different workers may wrap at different times (or not at all).
            self.epoch += 1
            epoch = self.epoch
        rng = random.Random()
        if self.seed < 0:
            seed = pytorch_worker_seed() + epoch
        else:
            seed = self.seed + epoch
        rng.seed(seed)
        return _shuffle(src, self.bufsize, self.initial, rng)


class ResampledShards2(IterableDataset):
    """An iterable dataset yielding a list of urls."""

    def __init__(
        self,
        urls,
        nshards=sys.maxsize,
        worker_seed=None,
        deterministic=False,
        epoch=-1,
    ):
        """Sample shards from the shard list with replacement.

        :param urls: a list of URLs as a Python list or brace notation string
        """
        super().__init__()
        urls = wds.shardlists.expand_urls(urls)
        self.urls = urls
        assert isinstance(self.urls[0], str)
        self.nshards = nshards
        self.rng = random.Random()
        self.worker_seed = pytorch_worker_seed if worker_seed is None else worker_seed
        self.deterministic = deterministic
        self.epoch = epoch

    def __iter__(self):
        """Return an iterator over the shards."""
        if isinstance(self.epoch, SharedEpoch):
            epoch = self.epoch.get_value()
        else:
            # NOTE: this is epoch tracking is problematic in a multiprocess (dataloader workers or train)
            # situation as different workers may wrap at different times (or not at all).
            self.epoch += 1
            epoch = self.epoch
        if self.deterministic:
            # reset seed w/ epoch if deterministic, worker seed should be deterministic due to arg.seed
            self.rng.seed(self.worker_seed() + epoch)            
        for _ in range(self.nshards):
            yield dict(url=self.rng.choice(self.urls))


def get_wds_dataset(args, preprocess_img, is_train, epoch=0, floor=False): ## modified
    input_shards = args.train_data if is_train else args.val_data
    
    # Display input_shards information in a concise way
    if isinstance(input_shards, list):
        if len(input_shards) > 10:
            # Show first 3 and last 3 files if list is long
            first_files = [os.path.basename(f) for f in input_shards[:3]]
            last_files = [os.path.basename(f) for f in input_shards[-3:]]
            shards_display = f"{len(input_shards)} files: {first_files} ... {last_files}"
        else:
            shards_display = f"{len(input_shards)} files: {[os.path.basename(f) for f in input_shards]}"
    elif isinstance(input_shards, str):
        if os.path.isdir(input_shards):
            shards_display = f"directory: {input_shards}"
        else:
            shards_display = f"pattern: {input_shards}"
    else:
        shards_display = str(input_shards)
    print(f"Loading dataset from: {shards_display}")
    assert input_shards is not None
    
    # If input_shards is a directory, convert it to a glob pattern
    captions_dir = None
    if os.path.isdir(input_shards):
        # Use absolute path for directory
        abs_input_shards = os.path.abspath(input_shards)
        # Check if this is CC3M dataset (has *_captions.json files)
        caption_files = glob.glob(os.path.join(abs_input_shards, "*_captions.json"))
        if caption_files:
            captions_dir = abs_input_shards
            logging.info(f"Detected CC3M dataset structure, found {len(caption_files)} caption files")
            # Load captions upfront
            load_cc3m_captions(captions_dir)
        
        # Try common WebDataset patterns
        tar_pattern = os.path.join(abs_input_shards, "*.tar")
        tar_gz_pattern = os.path.join(abs_input_shards, "*.tar.gz")
        tar_files = sorted(glob.glob(tar_pattern))
        tar_gz_files = sorted(glob.glob(tar_gz_pattern))
        if tar_files:
            # Convert to list of absolute paths for WebDataset
            # WebDataset can handle both glob patterns and file lists
            # Use sorted list of files for deterministic behavior
            input_shards = tar_files
            logging.info(f"Found {len(tar_files)} .tar files in {abs_input_shards}, using file list")
        elif tar_gz_files:
            input_shards = sorted(tar_gz_files)
            logging.info(f"Found {len(tar_gz_files)} .tar.gz files in {abs_input_shards}, using file list")
        else:
            # Fallback: use glob pattern (WebDataset will try to expand it)
            input_shards = tar_pattern
            logging.warning(f"No .tar or .tar.gz files found in {abs_input_shards}, trying glob pattern: {input_shards}")
    
    resampled = getattr(args, 'dataset_resampled', False) and is_train
    
    num_samples, num_shards = get_dataset_size(input_shards)
    # Display dataset info concisely
    if isinstance(input_shards, list) and len(input_shards) > 10:
        input_shards_display = f"{len(input_shards)} files (list)"
    else:
        input_shards_display = str(input_shards) if not isinstance(input_shards, list) or len(input_shards) <= 5 else f"{len(input_shards)} files"
    print(f"Dataset info: {num_samples} samples, {num_shards} shards, source: {input_shards_display}")
    if not num_samples:
        if is_train:
            num_samples = args.train_num_samples
            if not num_samples:
                raise RuntimeError(
                    'Currently, number of dataset samples must be specified for training dataset. '
                    'Please specify via `--train-num-samples` if no dataset length info present.')
        else:
            num_samples = args.val_num_samples or 0  # eval will just exhaust the iterator if not specified

    shared_epoch = SharedEpoch(epoch=epoch)  # create a shared epoch store to sync epoch to dataloader worker proc
    if resampled:
        pipeline = [ResampledShards2(input_shards, deterministic=True, epoch=shared_epoch)]
    else:
        pipeline = [wds.SimpleShardList(input_shards)]
    
    # at this point we have an iterator over all the shards
    if is_train:
        if not resampled:
            pipeline.extend([
                detshuffle2(
                    bufsize=_SHARD_SHUFFLE_SIZE,
                    initial=_SHARD_SHUFFLE_INITIAL,
                    seed=args.seed,
                    epoch=shared_epoch,
                ),
                wds.split_by_node,
                wds.split_by_worker,
            ])
        pipeline.extend([
            # at this point, we have an iterator over the shards assigned to each worker at each node
            tarfile_to_samples_nothrow,  # wds.tarfile_to_samples(handler=log_and_continue),
            wds.shuffle(
                bufsize=_SAMPLE_SHUFFLE_SIZE,
                initial=_SAMPLE_SHUFFLE_INITIAL,
            ),
        ])
    else:
        pipeline.extend([
            wds.split_by_worker,
            # at this point, we have an iterator over the shards assigned to each worker
            wds.tarfile_to_samples(handler=log_and_continue),
        ])
        
    pipeline.extend([
        wds.select(filter_no_caption_or_no_image),
        wds.decode("pilrgb", handler=log_and_continue),
    ])
    
    # Add CC3M caption loading step BEFORE rename (so we can add txt field)
    # This ensures captions are added before the rename step
    if captions_dir:
        pipeline.append(wds.map(add_cc3m_caption))
        logging.info("Added CC3M caption loading step to pipeline (before rename)")
    
    pipeline.extend([
        wds.rename(image="jpg;png", text="txt"),
    ])
    
    pipeline.extend([
        wds.map_dict(image=preprocess_img, text=preprocess_txt), # preprocess_img, preprocess_img_url
        wds.to_tuple("image", "text", "json"),
        wds.batched(args.batch_size, partial=not is_train)
    ])

    dataset = wds.DataPipeline(*pipeline)
    
    if is_train:
        if not resampled:
            required_workers = args.workers * args.world_size
            if num_shards < required_workers:
                # Auto-adjust workers if shards are insufficient
                max_workers = max(1, num_shards // args.world_size)
                if max_workers < args.workers:
                    logging.warning(
                        f'Number of shards ({num_shards}) is less than required workers ({required_workers}). '
                        f'Auto-adjusting workers from {args.workers} to {max_workers}.'
                    )
                    args.workers = max_workers
        # roll over and repeat a few samples to get same number of full batches on each node
        round_fn = math.floor if floor else math.ceil
        global_batch_size = args.batch_size * args.world_size
        num_batches = round_fn(num_samples / global_batch_size)
        num_workers = max(1, args.workers)
        num_worker_batches = round_fn(num_batches / num_workers)  # per dataloader worker
        num_batches = num_worker_batches * num_workers
        num_samples = num_batches * global_batch_size
        dataset = dataset.with_epoch(num_worker_batches)  # each worker is iterating over this
    else:
        # last batches are partial, eval is done on single (master) node
        num_batches = math.ceil(num_samples / args.batch_size)

    dataloader = wds.WebLoader(
        dataset,
        batch_size=None,
        shuffle=False,
        num_workers=args.workers,
        persistent_workers=True if args.workers > 0 else False,  # persistent_workers requires num_workers > 0
    )
    
    # add meta-data to dataloader instance for convenience
    dataloader.num_batches = num_batches
    dataloader.num_samples = num_samples

    return DataInfo(dataloader=dataloader, shared_epoch=shared_epoch)        
        

def get_csv_dataset(args, preprocess_fn, is_train, epoch=0):
    input_filename = args.train_data if is_train else args.val_data
    assert input_filename
    dataset = CsvDataset(
        input_filename,
        preprocess_fn,
        img_key=args.csv_img_key,
        caption_key=args.csv_caption_key,
        sep=args.csv_separator)
    num_samples = len(dataset)
    sampler = DistributedSampler(dataset) if args.distributed and is_train else None
    shuffle = is_train and sampler is None
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


class SyntheticDataset(Dataset):

    def __init__(self, transform=None, image_size=(224, 224), caption="Dummy caption", dataset_size=100):
        self.transform = transform
        self.image_size = image_size
        self.caption = caption
        self.image = Image.new('RGB', image_size)
        self.dataset_size = dataset_size

    def __len__(self):
        
        return self.dataset_size

    def __getitem__(self, idx):
        if self.transform is not None:
            image = self.transform(self.image)
            
        return image, preprocess_txt(self.caption)


def get_synthetic_dataset(args, preprocess_fn, is_train, epoch=0):
    image_size = preprocess_fn.transforms[0].size
    dataset = SyntheticDataset(
        transform=preprocess_fn, image_size=image_size, dataset_size=args.train_num_samples)
    num_samples = len(dataset)
    sampler = DistributedSampler(dataset) if args.distributed and is_train else None
    shuffle = is_train and sampler is None

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


def get_dataset_fn(data_path, dataset_type):
    if dataset_type == "webdataset":
        return get_wds_dataset
    elif dataset_type == "csv":
        return get_csv_dataset
    elif dataset_type == "synthetic":
        return get_synthetic_dataset
    elif dataset_type == "auto":
        # Check if it's a directory
        if os.path.isdir(data_path):
            # Check if directory contains .tar files (WebDataset format)
            tar_files = glob.glob(os.path.join(data_path, "*.tar"))
            if tar_files:
                return get_wds_dataset
            # Check if directory contains .json files (could be MSCOCO format)
            json_files = glob.glob(os.path.join(data_path, "*.json"))
            if json_files:
                # This might be MSCOCO format, but we'll use CSV dataset as fallback
                # Note: MSCOCO should be loaded via data_loader_adapter, not here
                return get_csv_dataset
            # Check if directory contains .parquet files
            parquet_files = glob.glob(os.path.join(data_path, "*.parquet"))
            if parquet_files:
                # Parquet format should be loaded via data_loader_adapter
                return get_csv_dataset
            # Default to WebDataset if directory exists
            return get_wds_dataset
        # Check file extension
        ext = data_path.split('.')[-1] if '.' in data_path else None
        if ext in ['csv', 'tsv']:
            return get_csv_dataset
        elif ext in ['tar']:
            return get_wds_dataset
        elif ext in ['json']:
            # JSON files (like MSCOCO captions) should be loaded via data_loader_adapter
            # But if we're here, try CSV as fallback
            return get_csv_dataset
        elif ext in ['parquet']:
            # Parquet files should be loaded via data_loader_adapter
            return get_csv_dataset
        else:
            raise ValueError(
                f"Tried to figure out dataset type, but failed for path: {data_path}. "
                f"Extension: {ext}. Please specify dataset_type explicitly.")
    else:
        raise ValueError(f"Unsupported dataset type: {dataset_type}")
    

def get_data(args, preprocess_fns, epoch=0):
    preprocess_train, preprocess_val = preprocess_fns
    data = {}

    if args.train_data or args.dataset_type == "synthetic":
        data["train"] = get_dataset_fn(args.train_data, args.dataset_type)(
            args, preprocess_val, is_train=True, epoch=epoch)

    if args.val_data:
        data["val"] = get_dataset_fn(args.val_data, args.dataset_type)(
            args, preprocess_val, is_train=False)

    # Only load ImageNet datasets if the attributes exist (optional)
    if hasattr(args, "imagenet_val") and args.imagenet_val is not None:
        data["imagenet-val"] = get_imagenet(args, preprocess_fns, "val")

    if hasattr(args, "imagenet_v2") and args.imagenet_v2 is not None:
        data["imagenet-v2"] = get_imagenet(args, preprocess_fns, "v2")

    return data


def get_data_val(args, preprocess_fns):
    preprocess_train, preprocess_val = preprocess_fns

    if args.val_data:
        data_val = get_dataset_fn(args.val_data, args.dataset_type)(
            args, preprocess_val, is_train=False)
        
    return data_val


def get_ms_data(args, preprocess_fns, epoch=0):
    preprocess_train, preprocess_val = preprocess_fns
    data = {}
    train_original_imgs = []
    train_original_texts = []
    non_train_original_imgs = []
    non_train_original_texts = []
    
    for t in range(20):
        
        train_original_imgs.extend(torch.load('./data/dataset/data_save/t_ori_imgs_' + str(t) + '.pt'))
        train_original_texts.extend(torch.load('./data/dataset/data_save/t_ori_texts' + str(t) + '.pt'))

        non_train_original_imgs.extend(torch.load('./data/dataset/data_save/nt_ori_imgs' + str(t) + '.pt'))
        non_train_original_texts.extend(torch.load('./data/dataset/data_save/nt_ori_texts' + str(t) + '.pt'))
        
        print(f"current loaded data is {t}")
        
    print(f"the length of the t_imgs and t_texts are {len(non_train_original_imgs)} and {len(non_train_original_texts)}")
    print(f"the length of the t_imgs and t_texts are {len(non_train_original_imgs)} and {len(non_train_original_texts)}")
        
    data["train"] = get_my_dataset_fn(args, train_original_imgs, train_original_texts, preprocess_train, is_train=True)
    data["val"] = get_my_dataset_fn(args, non_train_original_imgs, non_train_original_texts, preprocess_val, is_train=False)
    
    return data


def get_my_dataset_fn(args, imgs, texts, preprocess_fn, is_train):
    dataset = MyDataset(
        imgs, 
        texts,
        preprocess_fn
        )
    num_samples = len(dataset)
    sampler = DistributedSampler(dataset) if args.distributed and is_train else None
    shuffle = is_train and sampler is None
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


class MyDataset(Dataset):
    def __init__(self, images, texts, transforms):
        self.images = images
        self.captions = texts
        self.transforms = transforms
        logging.debug('Done loading data.')

    def __len__(self):
        
        return len(self.captions)

    def __getitem__(self, idx):
        images = self.transforms(self.images[idx])
        texts = tokenize([self.captions[idx]])[0]
        
        return images, texts

