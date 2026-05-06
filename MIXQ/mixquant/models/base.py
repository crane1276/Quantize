import os
import gc
import json
import torch
import torch.nn as nn
from tqdm import tqdm
from typing import List, Union, Dict, Optional
from safetensors.torch import save_file

from huggingface_hub import snapshot_download

try:
    # Older transformers provided `shard_checkpoint`; newer versions removed/renamed it.
    from transformers.modeling_utils import shard_checkpoint  # type: ignore
except ImportError:  # pragma: no cover
    def shard_checkpoint(state_dict, max_shard_size, weights_name):  # type: ignore
        """
        Fallback for newer `transformers`:
        keep everything in a single shard.

        Note: this is used only by `save_quantized`; benchmark import paths must not fail.
        """
        return {weights_name: state_dict}, None
from mixquant.modules.linear import   MixLinear_GEMM
from mixquant.modules.fp8_linear import FP8Linear
from mixquant.modules.fp8_mix_linear import MixLinear_FP8
from mixquant.Cache import MixLibCache
from mixquant.models.fp8_llama_fuser import fuse_fp8_llama_model

 

from mixquant.utils.module import get_named_linears, set_op_by_name, weight_only_map,eightbit_only_name
from transformers import AutoModelForCausalLM, AutoConfig, PreTrainedModel
from accelerate import init_empty_weights, load_checkpoint_in_model, infer_auto_device_map

class BaseForCausalLM(nn.Module):
    def __init__(self, model, model_type, is_quantized, quant_config):
        super().__init__()
        self.model:PreTrainedModel = model
        self.model_type:str = model_type
        self.is_quantized:bool = is_quantized
        self.search_result = None
        self.quant_config: Dict = quant_config
    
    def to(self, device: str):
        return self.model.to(device)
    
    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)
    
    def generate(self, *args, **kwargs):
        with torch.inference_mode():
            return self.model.generate(*args, **kwargs)


    @torch.no_grad()
    def quantize_mix(self, tokenizer=None, quant_config={},
                       calib_data: Union[str, List[str]]="pileval",
                       split="train", text_column="text", weight_only_map_str = None,
                       act_scales_path: Optional[str] = None):
        self.quant_config = quant_config
        quant_config["version"] = "MIX"
        quant_config["q_group_size"] = 128
        from  mixquant.quantize.mixquant import MixQuantizer

        quantizer = MixQuantizer(
            self, self.model, tokenizer, quant_config["w_bit"], quant_config["q_group_size"],
            quant_config["version"], weight_only_map_str=weight_only_map_str,
            act_scales_path=act_scales_path)
        quantizer.quantize()
        self.is_quantized = True




    @torch.no_grad()
    def quantize_quik(self, tokenizer=None, quant_config={},
                       calib_data: Union[str, List[str]]="pileval",
                       split="train", text_column="text",
                       act_scales_path: Optional[str] = None):
        self.quant_config = quant_config
        quant_config["version"] = "QUIK"
        quant_config["q_group_size"] = -1
        from  mixquant.quantize.mixquant import MixQuantizer

        quantizer = MixQuantizer(
            self, self.model, tokenizer, quant_config["w_bit"], quant_config["q_group_size"],
            quant_config["version"], act_scales_path=act_scales_path)
        quantizer.quantize_QUIK()
        self.is_quantized = True

    @staticmethod
    def fuse_layers(model, quant_config,mix=False,cache=None):
        pass

    def save_quantized(self, save_dir, safetensors=False, shard_size="10GB"):
        save_dir = save_dir[:-1] if save_dir[-1] == '/' else save_dir

        # Save model
        class EmptyModule(nn.Module):
            def __init__(self): super(EmptyModule, self).__init__()
            def forward(self, x): return x

        # Save model files with empty state dict
        self.model.save_pretrained(save_dir, state_dict=EmptyModule().state_dict())

        # Remove empty state dict
        if os.path.exists(f'{save_dir}/pytorch_model.bin'):
            os.remove(f'{save_dir}/pytorch_model.bin')
        else:
            print("do not have the file ", f'{save_dir}/pytorch_model.bin')
        # model_name has no extension, add it when saving state_dict
        model_name = 'model.safetensors' if safetensors else 'pytorch_model.bin'

        # shard checkpoint into chunks (10GB default)
        shards, index = shard_checkpoint(
            self.model.state_dict(), 
            max_shard_size=shard_size, 
            weights_name=model_name
        )

        for shard_file, shard in shards.items():
            if safetensors:
                # safetensors must be in the same memory, so we duplicate and use contiguous memory
                shard = {k: v.clone().contiguous() for k, v in shard.items()}
                save_file(shard, os.path.join(save_dir, shard_file), metadata={"format": "pt"})
            else:
                torch.save(shard, os.path.join(save_dir, shard_file))

        # save shard index
        if index is not None:
            with open(f'{save_dir}/{model_name}.index.json', 'w+') as file:
                file.write(json.dumps(index, indent=4))

        # Save config
        with open(f'{save_dir}/quant_config.json', 'w+') as file:
            file.write(json.dumps(self.quant_config, indent=4))
        
        
    @classmethod
    def from_pretrained(self, model_path, model_type, torch_dtype: torch.dtype = torch.float16, 
                        trust_remote_code=True, safetensors=False, device_map=None,
                        mix = True,
                        **model_init_kwargs):
        

        # Get weights path and quant config
        model_weights_path, config, quant_config = self._load_config(
            self, model_path, '', safetensors, trust_remote_code=trust_remote_code
        )
        if device_map is None:
            with init_empty_weights():
                model = AutoModelForCausalLM.from_config(config=config, torch_dtype=torch_dtype, trust_remote_code=trust_remote_code)

            # Get device map
            device_map = infer_auto_device_map(
                model,
                no_split_module_classes=[self.layer_type], 
                dtype=torch_dtype
            )
            del model

        # If not quantized, must load with AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            model_weights_path,
            trust_remote_code=trust_remote_code,
            torch_dtype=torch_dtype,
            use_safetensors=safetensors,
            **model_init_kwargs
        )

        model.eval()

        return self(model, model_type, is_quantized=False, quant_config=quant_config)
    



    @classmethod
    def from_quantized(self, model_path, model_type, model_filename='', 
                             max_new_tokens=None, torch_dtype=torch.float16, 
                             trust_remote_code=True, safetensors=False, is_quantized=True, 
                             fuse_layers=False, version="1.0",
                             max_memory=None, offload_folder=None,
                             mix=False, cache=None):
        # [STEP 1-2] Load weights path and configs
        model_weights_path, config, quant_config = self._load_config(
            self, model_path, model_filename, safetensors, version, 
            trust_remote_code, max_new_tokens=max_new_tokens
        )
        self.quant_config = quant_config
        # [STEP 3] Load model
        with init_empty_weights():
            model = AutoModelForCausalLM.from_config(config=config, torch_dtype=torch_dtype, trust_remote_code=trust_remote_code)
        
        if self.quant_config["version"] == "FP8":
            self.quant_config = self._normalize_fp8_quant_config(self.quant_config)
            # FP8 follows the same from_quantized entrypoint as INT:
            # build empty graph -> replace linear modules -> load offline fp8 checkpoint.
            self._load_fp8_quantized_modules(self, model, self.quant_config)
            model.tie_weights()
            # Keep single-GPU default consistent with benchmark expectations.
            if max_memory is None and offload_folder is None:
                device_map = {"": "cuda"} if fuse_layers else {"": "cpu"}
            else:
                device_map = infer_auto_device_map(
                    model,
                    no_split_module_classes=[self.layer_type],
                    max_memory=max_memory,
                    dtype=torch_dtype,
                )
            print(device_map)
            fp8_ckpt = model_weights_path if os.path.isfile(model_weights_path) else os.path.join(model_weights_path, "fp8_model.pt")
            compact_layout = str(self.quant_config.get("checkpoint_layout", "")).startswith("compact_fp8_main")
            if compact_layout:
                # Memory-first loading path:
                # 1) materialize weights on CPU,
                # 2) drop any redundant legacy tensors if present,
                # 3) dispatch to CUDA afterwards.
                # This avoids large transient GPU spikes during direct checkpoint->CUDA loading.
                sd = torch.load(fp8_ckpt, map_location="cpu", weights_only=False)
                for k in list(sd.keys()):
                    if (
                        k.endswith(".weight_main_cache")
                        or k.endswith(".weight_fp8")
                        or k.endswith(".fp_weight_t")
                    ):
                        sd.pop(k, None)
                model.load_state_dict(sd, strict=False, assign=True)
                del sd
            else:
                # Legacy fallback path for old FP8 artifacts with redundant full tensors.
                sd = torch.load(fp8_ckpt, map_location="cpu", weights_only=False)
                has_compact_main = any(k.endswith(".weight_fp8_main") for k in sd.keys())
                if has_compact_main:
                    for k in list(sd.keys()):
                        if (
                            k.endswith(".weight_main_cache")
                            or k.endswith(".weight_fp8")
                            or k.endswith(".fp_weight_t")
                        ):
                            sd.pop(k, None)
                model.load_state_dict(sd, strict=False, assign=True)
                del sd
            self._compact_fp8_runtime_weights(model)

            if fuse_layers and model_type == "llama":
                fp8_cache = cache if cache is not None else MixLibCache(bit=8)
                use_scaled_mm = self._as_bool(self.quant_config.get("use_scaled_mm", True))
                fuse_fp8_llama_model(
                    model,
                    cache=fp8_cache,
                    streamlined_rmsnorm=False,
                    ft_mixlib_norm=True,
                )

            from accelerate import dispatch_model
            model = dispatch_model(
                model,
                device_map=device_map,
                offload_dir=offload_folder
            )
            return self(model, model_type, is_quantized=is_quantized, quant_config=quant_config)

        if mix is True:
            if self.quant_config["version"] == "QUIK":
                print("-------------quik----------")
                self._load_quik_quantized_modules(self, model, cache)
                fuse_layers = False   
                
            else:

                print("-------------mix----------")
                self._load_mix_quantized_modules(self, model, cache)    
        else:
            raise NotImplementedError
        

        model.tie_weights()

        # Get device map
        device_map = infer_auto_device_map(
            model,
            no_split_module_classes=[self.layer_type], 
            max_memory=max_memory,
            dtype=torch_dtype
        )
        print(device_map)
        # Load checkpoint
        #device_map = {"":"cuda"}

        load_checkpoint_in_model(
            model,
            checkpoint=model_weights_path,
            device_map=device_map,
            offload_folder=offload_folder,
            dtype=torch_dtype
        )
        
        # Dispath to devices

        if fuse_layers:
            self.fuse_layers(model, quant_config, mix, cache)

            # Offloading dispatch
        from accelerate import dispatch_model
        model = dispatch_model(
            model,
            device_map=device_map,
            offload_dir=offload_folder
        )



        return self(model, model_type, is_quantized=is_quantized, quant_config=quant_config)

    def _load_config(self, model_path, model_filename, safetensors=False, 
                           version="Mix", trust_remote_code=True, max_new_tokens=4096):
        # [STEP 1] Download model if path is not a directory
        if not os.path.isdir(model_path):
            ignore_patterns = ["*msgpack*", "*h5*"]
            if safetensors:
                ignore_patterns.extend(["*.pt*", "*.bin*"])
            else:
                ignore_patterns.append("*.safetensors*")
            
            model_path = snapshot_download(model_path, ignore_patterns=ignore_patterns)
        
        if model_filename != '':
            model_weights_path =  model_filename
        else:
            model_weights_path = model_path

        # [STEP 2] quant_config.json/quant_config_fp8.json：权重与基座分目录时（bench: model_path=HF 基座, quant_file=量化输出），
        # 必须能从量化目录读到 w_bit；否则 w_bit=0 会导致 MixLinear_GEMM 不注册 q_weight，fuse 失败。
        quant_config = None
        _candidates = []
        if model_weights_path:
            _candidates.append(model_weights_path)
            if os.path.isfile(model_weights_path):
                _candidates.append(os.path.dirname(model_weights_path))
        if model_path:
            _candidates.append(model_path)
        _seen = set()
        for root in _candidates:
            if not root or root in _seen:
                continue
            _seen.add(root)
            qcp = os.path.join(root, "quant_config.json")
            qcp_fp8 = os.path.join(root, "quant_config_fp8.json")
            if os.path.isfile(qcp):
                with open(qcp, "r", encoding="utf-8") as file:
                    quant_config = json.loads(file.read())
                break
            if os.path.isfile(qcp_fp8):
                with open(qcp_fp8, "r", encoding="utf-8") as file:
                    quant_config = json.loads(file.read())
                quant_config["version"] = "FP8"
                break
        if quant_config is None:
            print("use oneline quant methods")
            quant_config = {"w_bit": 0, "version": version}
        
        
        # Load model config and set max generation length
        if max_new_tokens is None and hasattr(self, 'max_new_tokens_key'):
            config = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)
            config.max_new_tokens = getattr(config, self.max_new_tokens_key)
        else:
            max_new_tokens = 2048 if max_new_tokens is None else max_new_tokens
            config = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)
            config.max_new_tokens = max_new_tokens
        
        print(config)
        return model_weights_path, config, quant_config

    def _load_fp8_quantized_modules(self, model, quant_config):
        layers = self.get_model_layers(model)
        runtime_cfg = quant_config.get("runtime", {})
        layout_cfg = quant_config.get("layout", {})
        use_scaled_mm = self._as_bool(runtime_cfg.get("use_scaled_mm", quant_config.get("use_scaled_mm", True)))
        fp_index_map = layout_cfg.get("fp_index_map", quant_config.get("fp_index_map", {}))
        compact_layout = str(quant_config.get("checkpoint_layout", "")).startswith("compact_fp8_main")

        for i in tqdm(range(len(layers)), desc="Replacing FP8 layers..."):
            layer = layers[i]
            named_linears = get_named_linears(layer)
            for name, module in named_linears.items():
                q_linear = MixLinear_FP8(
                    module.in_features,
                    module.out_features,
                    module.bias is not None,
                    dev="cpu",
                    bit=8,
                    weight_only=False,
                    cache=None,
                    fp_features_num=int(layout_cfg.get("fp_features", quant_config.get("fp_features", 256))),
                    name=f"{i}.{name}",
                    use_scaled_mm=use_scaled_mm,
                )
                if compact_layout:
                    q_linear.weight_fp8 = torch.empty(0, dtype=torch.float8_e4m3fn)
                    q_linear.weight_main_cache = torch.empty(0, dtype=torch.float16)
                else:
                    # Legacy compatibility for old FP8 checkpoints.
                    q_linear.weight_fp8 = torch.empty(
                        module.out_features, module.in_features, dtype=torch.float8_e4m3fn
                    )
                    q_linear.weight_main_cache = torch.empty(
                        module.out_features, module.in_features, dtype=torch.float16
                    )
                key = f"{i}.{name}"
                fp_idx_list = fp_index_map.get(key, [])
                if fp_idx_list:
                    fp_idx = torch.tensor(fp_idx_list, dtype=torch.long)
                    full_idx = torch.arange(module.in_features, dtype=torch.long)
                    int_idx = full_idx[~torch.isin(full_idx, fp_idx)]
                    q_linear.fp_indices = fp_idx
                    q_linear.int_indices = int_idx
                    q_linear.fp_features_num = int(fp_idx.numel())
                    q_linear.int_features_num = int(int_idx.numel())
                    q_linear.weight_fp8_main = torch.empty(
                        module.out_features, q_linear.int_features_num, dtype=torch.float8_e4m3fn
                    )
                    q_linear.fp_weight = torch.empty(
                        module.out_features, q_linear.fp_features_num, dtype=torch.float16
                    )
                    # Keep transposed outlier cache ephemeral by default to avoid
                    # a second persistent outlier matrix at load time/runtime.
                    q_linear.fp_weight_t = torch.empty(0, dtype=torch.float16)
                else:
                    q_linear.fp_indices = torch.tensor([], dtype=torch.long)
                    q_linear.int_indices = torch.arange(module.in_features, dtype=torch.long)
                    q_linear.fp_features_num = 0
                    q_linear.int_features_num = module.in_features
                    q_linear.weight_fp8_main = torch.empty(
                        module.out_features, module.in_features, dtype=torch.float8_e4m3fn
                    )
                set_op_by_name(layer, name, q_linear)

    @staticmethod
    def _as_bool(v):
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.strip().lower() in ("1", "true", "yes", "on")
        return bool(v)

    @staticmethod
    def _normalize_fp8_quant_config(cfg):
        out = dict(cfg)
        out.setdefault("w_bit", 8)
        # Keep legacy artifacts on legacy load path when layout marker is absent.
        out.setdefault("checkpoint_layout", "")
        runtime = dict(out.get("runtime", {}))
        runtime.setdefault("kernel", "mixlib_fp8")
        runtime.setdefault("use_scaled_mm", out.get("use_scaled_mm", True))
        out["runtime"] = runtime
        layout = dict(out.get("layout", {}))
        layout.setdefault("main_weight_key", "weight_fp8_main")
        layout.setdefault("main_scale_key", "weight_scale")
        layout.setdefault("outlier_index_key", "fp_indices")
        layout.setdefault("outlier_weight_key", "fp_weight")
        layout.setdefault("fp_features", out.get("fp_features", 256))
        layout.setdefault("fp_index_map", out.get("fp_index_map", {}))
        out["layout"] = layout
        out.setdefault("fp_features", int(layout.get("fp_features", 256)))
        out.setdefault("use_scaled_mm", bool(runtime.get("use_scaled_mm", True)))
        out.setdefault("fp_index_map", layout.get("fp_index_map", {}))
        return out

    @staticmethod
    @torch.no_grad()
    def _compact_fp8_runtime_weights(model):
        # Convert legacy full FP8 tensors to compact runtime form immediately after load.
        # This reduces peak VRAM and aligns FP8 runtime storage closer to INT path behavior.
        for m in model.modules():
            if not isinstance(m, FP8Linear):
                continue
            if m.weight_fp8_main.numel() == 0 and m.weight_fp8.numel() > 0:
                if m.int_indices.numel() > 0:
                    m.weight_fp8_main = m.weight_fp8[:, m.int_indices].contiguous()
                else:
                    m.weight_fp8_main = m.weight_fp8.contiguous()
            if m.weight_fp8.numel() > 0:
                m.weight_fp8 = torch.empty(0, device=m.weight_scale.device, dtype=torch.float8_e4m3fn)
            if m.weight_main_cache.numel() > 0:
                m.weight_main_cache = torch.empty(0, device=m.weight_scale.device, dtype=torch.float16)
            if m.fp_weight_t.numel() > 0:
                m.fp_weight_t = torch.empty(0, device=m.weight_scale.device, dtype=torch.float16)




    def _load_mix_quantized_modules(self, model, MixGemmcache):
        # Real quantization of weights

        # Get blocks of model
        layers = self.get_model_layers(model)

        if isinstance(model.config.architectures,list):
            name = model.config.architectures[0]
        else:
            name = model.config.architectures
        weight_only_name = weight_only_map[ name ]
        for i in tqdm(range(len(layers)), desc="Replacing mixed layers..."):
            layer = layers[i]

            # Get every linear layer in a block
            named_linears = get_named_linears(layer)

            
            for name, module in named_linears.items():

                

                weight_only = False

                for key in weight_only_name:
                    if key in  name:
                        weight_only = True
                        break
                bit =  self.quant_config['w_bit']

                fp_features_num = 128

                        


                if bit == 4:
                    for key in eightbit_only_name:
                        if key in  name:
                            bit = 8
                            weight_only = False 

                # if MixGemmcache.eval_ppl == True:
                #     if "down" in name:
                #         weight_only = True

                name_ = str(i) + name

                # print(name_)
                # print(weight_only)
                # print('----')
                if weight_only is True:

                    q_linear =  MixLinear_GEMM.from_linear(module,
                                            bit =  bit,
                                            weight_only = weight_only, 
                                            init_only = True,
                                            cache = MixGemmcache, name = name_, fp_features_num = fp_features_num)
                    


                else:
                    q_linear =  MixLinear_GEMM.from_linear(module,
                                            bit =  bit,
                                            weight_only = weight_only, 
                                            init_only = True,
                                            cache = MixGemmcache, name = name_, fp_features_num = fp_features_num)

 
                q_linear.to(next(layer.parameters()).device)
                
                set_op_by_name(layer, name, q_linear)


            torch.cuda.empty_cache()
            gc.collect()



    def _load_quik_quantized_modules(self, model, MixGemmcache):
            # Real quantization of weights
            from mixquant.modules.qlinear import   MixedQLinear
            # Get blocks of model
            layers = self.get_model_layers(model)

            if isinstance(model.config.architectures,list):
                name = model.config.architectures[0]
            else:
                name = model.config.architectures
            weight_only_name = weight_only_map[ name ]
            for i in tqdm(range(len(layers)), desc="Replacing quik layers..."):
                layer = layers[i]

                # Get every linear layer in a block
                named_linears = get_named_linears(layer)

                
                for name, module in named_linears.items():


                    weight_8bit_only = False

 
 

                    for key in eightbit_only_name:
                        if key in  name:
                            weight_8bit_only = False 



                    if weight_8bit_only is True:

                        q_linear =  MixedQLinear.from_linear(module,
                                    module.in_features, module.out_features,  
                                    fp_features_num=256, init_only = True,
                                    bits=8)


                    else:
                        q_linear =  MixedQLinear.from_linear(module,
                                    module.in_features, module.out_features,  
                                    fp_features_num=256, 
                                    init_only = True,
                                    bits=4)

                    
                    q_linear.to(next(layer.parameters()).device)
                    set_op_by_name(layer, name, q_linear)


                torch.cuda.empty_cache()
                gc.collect()
