{
 "schema": "ninfer.device-route-profiles",
 "schema_version": 2,
 "devices": [
  {
   "hardware_class": "nvidia-geforce-rtx-4090-sm89",
   "multiprocessors": 128,
   "origin": "ninfer-calibrate on NVIDIA GeForce RTX 4090",
   "calibration": {
    "route_catalog": "cefaa4d986afcc18",
    "ninfer_build": "2026-11-28.1-149-gc778b350-dirty",
    "cuda_driver": 13020,
    "cuda_runtime": 13050,
    "date": "2026-11-29T17:42:21Z"
   },
   "routes": {
    "attn_i8_small/h24/int8/w1": [
     [
      8192,
      "8x2x32p"
     ],
     [
      1048576,
      ""
     ]
    ],
    "attn_i8_small/h24/int8/w2": [
     [
      8192,
      "4x2x32qe"
     ],
     [
      65536,
      "4x2x32q"
     ],
     [
      1048576,
      ""
     ]
    ],
    "attn_i8_small/h24/int8/w3": [
     [
      1048576,
      "8x2x32q"
     ]
    ],
    "attn_i8_small/h24/int8/w4": [
     [
      1048576,
      "8x2x32q"
     ]
    ],
    "attn_i8_small/h24/int8/w5": [
     [
      1048576,
      "8x2x32q"
     ]
    ],
    "attn_i8_small/h24/int8/w6": [
     [
      8192,
      "12x1x32q"
     ],
     [
      1048576,
      "12x1x32qe"
     ]
    ],
    "attn_i8_small/h24/int8/w7": [
     [
      8192,
      "12x1x32q"
     ],
     [
      1048576,
      "12x1x32qe"
     ]
    ],
    "attn_i8_small/h24/int8/w8": [
     [
      8192,
      "12x1x32q"
     ],
     [
      65536,
      "12x1x32qe"
     ],
     [
      1048576,
      "12x1x64d"
     ]
    ],
    "attn_i8_small/h24/rk2v4-e8/w1": [
     [
      8192,
      "16x1x32"
     ],
     [
      1048576,
      ""
     ]
    ],
    "attn_i8_small/h24/rk2v4-e8/w2": [
     [
      8192,
      "16x1x32"
     ],
     [
      65536,
      "4x2x32e"
     ],
     [
      1048576,
      ""
     ]
    ],
    "attn_i8_small/h24/rk2v4-e8/w3": [
     [
      1048576,
      "4x2x32qe"
     ]
    ],
    "attn_i8_small/h24/rk2v4-e8/w4": [
     [
      1048576,
      "4x2x32qe"
     ]
    ],
    "attn_i8_small/h24/rk2v4-e8/w5": [
     [
      1048576,
      "4x2x32qe"
     ]
    ],
    "attn_i8_small/h24/rk2v4-e8/w6": [
     [
      8192,
      "12x1x32q"
     ],
     [
      1048576,
      ""
     ]
    ],
    "attn_i8_small/h24/rk2v4-e8/w7": [
     [
      8192,
      "12x1x32qe"
     ],
     [
      1048576,
      ""
     ]
    ],
    "attn_i8_small/h24/rk2v4-e8/w8": [
     [
      65536,
      "12x1x32q"
     ],
     [
      1048576,
      ""
     ]
    ],
    "attn_i8_small/h24/rk4v4-e8/w1": [
     [
      8192,
      "16x1x32"
     ],
     [
      1048576,
      "4x2x32e"
     ]
    ],
    "attn_i8_small/h24/rk4v4-e8/w2": [
     [
      8192,
      "16x1x32e"
     ],
     [
      65536,
      "4x2x32q"
     ],
     [
      1048576,
      "4x2x32e"
     ]
    ],
    "attn_i8_small/h24/rk4v4-e8/w3": [
     [
      65536,
      "4x2x32q"
     ],
     [
      1048576,
      "4x2x32qe"
     ]
    ],
    "attn_i8_small/h24/rk4v4-e8/w4": [
     [
      65536,
      "4x2x32q"
     ],
     [
      1048576,
      "4x2x32qe"
     ]
    ],
    "attn_i8_small/h24/rk4v4-e8/w5": [
     [
      8192,
      "4x2x32qe"
     ],
     [
      65536,
      "4x2x32q"
     ],
     [
      1048576,
      "4x2x32qe"
     ]
    ],
    "attn_i8_small/h24/rk4v4-e8/w6": [
     [
      1048576,
      "12x1x32qe"
     ]
    ],
    "attn_i8_small/h24/rk4v4-e8/w7": [
     [
      1048576,
      "12x1x32qe"
     ]
    ],
    "attn_i8_small/h24/rk4v4-e8/w8": [
     [
      1048576,
      "12x1x32qe"
     ]
    ],
    "attn_i8_small/h24/rk4v4/w1": [
     [
      8192,
      "16x1x32"
     ],
     [
      65536,
      "4x2x32q"
     ],
     [
      1048576,
      "4x2x32e"
     ]
    ],
    "attn_i8_small/h24/rk4v4/w2": [
     [
      8192,
      "4x2x32e"
     ],
     [
      65536,
      "4x2x32qe"
     ],
     [
      1048576,
      "4x2x32e"
     ]
    ],
    "attn_i8_small/h24/rk4v4/w3": [
     [
      1048576,
      "4x2x32qe"
     ]
    ],
    "attn_i8_small/h24/rk4v4/w4": [
     [
      8192,
      "4x2x32q"
     ],
     [
      1048576,
      "4x2x32qe"
     ]
    ],
    "attn_i8_small/h24/rk4v4/w5": [
     [
      1048576,
      "4x2x32qe"
     ]
    ],
    "attn_i8_small/h24/rk4v4/w6": [
     [
      1048576,
      "12x1x32qe"
     ]
    ],
    "attn_i8_small/h24/rk4v4/w7": [
     [
      1048576,
      "12x1x32qe"
     ]
    ],
    "attn_i8_small/h24/rk4v4/w8": [
     [
      1048576,
      "12x1x32qe"
     ]
    ],
    "attn_i8_small/h24/rk8v4/w1": [
     [
      1048576,
      ""
     ]
    ],
    "attn_i8_small/h24/rk8v4/w2": [
     [
      65536,
      "4x2x32"
     ],
     [
      1048576,
      "4x2x32e"
     ]
    ],
    "attn_i8_small/h24/rk8v4/w3": [
     [
      8192,
      "4x2x32e"
     ],
     [
      65536,
      ""
     ],
     [
      1048576,
      "8x2x32q"
     ]
    ],
    "attn_i8_small/h24/rk8v4/w4": [
     [
      8192,
      "8x2x32q"
     ],
     [
      65536,
      "4x2x32qe"
     ],
     [
      1048576,
      "8x2x32q"
     ]
    ],
    "attn_i8_small/h24/rk8v4/w5": [
     [
      8192,
      "16x1x32"
     ],
     [
      1048576,
      "8x2x32q"
     ]
    ],
    "attn_i8_small/h24/rk8v4/w6": [
     [
      1048576,
      "12x1x32qe"
     ]
    ],
    "attn_i8_small/h24/rk8v4/w7": [
     [
      65536,
      "12x1x32q"
     ],
     [
      1048576,
      "12x1x32qe"
     ]
    ],
    "attn_i8_small/h24/rk8v4/w8": [
     [
      8192,
      "12x1x32q"
     ],
     [
      1048576,
      "12x1x32qe"
     ]
    ],
    "attn_pack_gqa": [
     [
      1,
      ""
     ]
    ],
    "attn_parallel_tiles": [
     [
      1,
      ""
     ]
    ],
    "attn_prompt_fast": [
     [
      1,
      "on"
     ]
    ],
    "attn_prompt_split": [
     [
      1,
      ""
     ]
    ],
    "attn_pv_f16": [
     [
      1,
      "on"
     ]
    ],
    "gdn_two_stage/h32": [
     [
      2147483647,
      "on"
     ]
    ],
    "gdn_two_stage/h48": [
     [
      2147483647,
      "on"
     ]
    ],
    "t2_i8_route": [
     [
      192,
      ""
     ]
    ],
    "t2_i8_small/248320x5120": [
     [
      32,
      ""
     ]
    ],
    "t2_i8_small/34816x5120": [
     [
      7,
      ""
     ],
     [
      8,
      "r64c16"
     ],
     [
      32,
      ""
     ],
     [
      40,
      "r32c40"
     ],
     [
      48,
      "r32c48"
     ],
     [
      56,
      "r32c56"
     ],
     [
      64,
      ""
     ]
    ],
    "t2_i8_small/4096+12288x5120": [
     [
      16,
      ""
     ],
     [
      24,
      "r64c32"
     ],
     [
      32,
      "r32c32s3m2"
     ],
     [
      48,
      "r32c48"
     ],
     [
      56,
      "r32c56"
     ],
     [
      64,
      "r64c32"
     ]
    ],
    "t2_i8_small/5120x17408": [
     [
      1,
      "r16c8"
     ],
     [
      10,
      ""
     ],
     [
      12,
      "r16c8s3m5"
     ],
     [
      16,
      ""
     ],
     [
      20,
      "r16c32s3"
     ],
     [
      24,
      "r16c32"
     ],
     [
      32,
      "r16c32s3"
     ],
     [
      48,
      "r32c48s3"
     ],
     [
      56,
      "r32c56"
     ],
     [
      64,
      "r16c32"
     ]
    ],
    "t2_i8_small/5120x6144": [
     [
      8,
      ""
     ],
     [
      10,
      "r16c8w1"
     ],
     [
      12,
      "r16c8"
     ],
     [
      16,
      ""
     ],
     [
      20,
      "r16c32s3"
     ],
     [
      32,
      "r16c32"
     ],
     [
      48,
      "r32c48s3"
     ],
     [
      56,
      "r16c32"
     ],
     [
      64,
      "r16c32s3"
     ]
    ],
    "t2_i8_small/7168+7168x5120": [
     [
      16,
      ""
     ],
     [
      28,
      "r64c32"
     ],
     [
      32,
      "r32c32s3m2"
     ],
     [
      48,
      "r32c48"
     ],
     [
      56,
      "r32c56"
     ],
     [
      64,
      "r64c32"
     ]
    ]
   }
  }
 ]
}
