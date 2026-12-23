# sweep-base

SDIM revision `750c0bfead752161ee872453d38aab1239e8a3a5`.

Run the grid with `--threads 1,4,16,64 --circuits rot-d5,rot-d11 --steps frame_sample,dem_sample,decoder_setup,decode --batches 1024,65536 --outputs default,packed --tools sdim,stim,pymatching,xtim`. The [protocol](README.md) describes the common flags and environment.

Across both orders there were 416 measurements, 288 unsupported cases and 0 cases above the size limit.

| Circuit | Threads | Step | Shots | Form | Tool | Unit | SDIM first | SDIM last |
|---|---:|---|---:|---|---|---|---:|---:|
| rot-d11 | 1 | decode | 1024 | — | pymatching | µs/shot | 4.99826 | 5.029772 |
| rot-d11 | 1 | decode | 1024 | — | sdim | µs/shot | 2.007444 | 2.037824 |
| rot-d11 | 1 | decode | 65536 | — | pymatching | µs/shot | 5.121439 | 5.104026 |
| rot-d11 | 1 | decode | 65536 | — | sdim | µs/shot | 1.93056 | 1.94196 |
| rot-d11 | 1 | decoder_setup | — | — | pymatching | µs/call | 25814.84 | 24230.88 |
| rot-d11 | 1 | decoder_setup | — | — | sdim | µs/call | 4745.982 | 4655.168 |
| rot-d11 | 1 | dem_sample | 1024 | default | sdim | µs/shot | 0.38509 | 0.3840848 |
| rot-d11 | 1 | dem_sample | 1024 | default | stim | µs/shot | 5.556371 | 5.544202 |
| rot-d11 | 1 | dem_sample | 1024 | packed | sdim | µs/shot | 0.3593539 | 0.356533 |
| rot-d11 | 1 | dem_sample | 1024 | packed | stim | µs/shot | 5.367684 | 5.375025 |
| rot-d11 | 1 | dem_sample | 1024 | packed | xtim | µs/shot | 0.2136779 | 0.2134611 |
| rot-d11 | 1 | dem_sample | 65536 | default | sdim | µs/shot | 0.4479483 | 0.436166 |
| rot-d11 | 1 | dem_sample | 65536 | default | stim | µs/shot | 4.525111 | 4.520378 |
| rot-d11 | 1 | dem_sample | 65536 | packed | sdim | µs/shot | 0.3318414 | 0.332152 |
| rot-d11 | 1 | dem_sample | 65536 | packed | stim | µs/shot | 5.359403 | 5.35567 |
| rot-d11 | 1 | dem_sample | 65536 | packed | xtim | µs/shot | 0.211667 | 0.210467 |
| rot-d11 | 1 | frame_sample | 1024 | default | sdim | µs/shot | 0.797981 | 0.7945325 |
| rot-d11 | 1 | frame_sample | 1024 | default | stim | µs/shot | 3.806433 | 3.789996 |
| rot-d11 | 1 | frame_sample | 1024 | packed | sdim | µs/shot | 0.7835871 | 0.7832995 |
| rot-d11 | 1 | frame_sample | 1024 | packed | stim | µs/shot | 3.605928 | 3.606521 |
| rot-d11 | 1 | frame_sample | 1024 | packed | xtim | µs/shot | 0.7422828 | 0.7447097 |
| rot-d11 | 1 | frame_sample | 65536 | default | sdim | µs/shot | 0.3480165 | 0.349083 |
| rot-d11 | 1 | frame_sample | 65536 | default | stim | µs/shot | 4.371934 | 4.372938 |
| rot-d11 | 1 | frame_sample | 65536 | packed | sdim | µs/shot | 0.3280899 | 0.3272048 |
| rot-d11 | 1 | frame_sample | 65536 | packed | stim | µs/shot | 5.184004 | 5.167997 |
| rot-d11 | 1 | frame_sample | 65536 | packed | xtim | µs/shot | 0.3519657 | 0.3519649 |
| rot-d11 | 16 | decode | 1024 | — | pymatching | µs/shot | 5.09422 | 5.128689 |
| rot-d11 | 16 | decode | 1024 | — | sdim | µs/shot | 1.9983 | 1.99455 |
| rot-d11 | 16 | decode | 65536 | — | pymatching | µs/shot | 5.197639 | 5.197738 |
| rot-d11 | 16 | decode | 65536 | — | sdim | µs/shot | 1.953888 | 1.929317 |
| rot-d11 | 16 | decoder_setup | — | — | pymatching | µs/call | 25998.58 | 26066.03 |
| rot-d11 | 16 | decoder_setup | — | — | sdim | µs/call | 4691.429 | 4574.424 |
| rot-d11 | 16 | dem_sample | 1024 | default | sdim | µs/shot | 0.4343957 | 0.4350794 |
| rot-d11 | 16 | dem_sample | 1024 | default | stim | µs/shot | 5.616841 | 5.64937 |
| rot-d11 | 16 | dem_sample | 1024 | packed | sdim | µs/shot | 0.3657365 | 0.3606625 |
| rot-d11 | 16 | dem_sample | 1024 | packed | stim | µs/shot | 5.439739 | 5.446028 |
| rot-d11 | 16 | dem_sample | 1024 | packed | xtim | µs/shot | 0.2368069 | 0.2350776 |
| rot-d11 | 16 | dem_sample | 65536 | default | sdim | µs/shot | 0.1448995 | 0.1461443 |
| rot-d11 | 16 | dem_sample | 65536 | default | stim | µs/shot | 4.577335 | 4.60932 |
| rot-d11 | 16 | dem_sample | 65536 | packed | sdim | µs/shot | 0.06748841 | 0.06743785 |
| rot-d11 | 16 | dem_sample | 65536 | packed | stim | µs/shot | 5.443466 | 5.342752 |
| rot-d11 | 16 | dem_sample | 65536 | packed | xtim | µs/shot | 0.0164787 | 0.01656208 |
| rot-d11 | 16 | frame_sample | 1024 | default | sdim | µs/shot | 0.8016897 | 0.789584 |
| rot-d11 | 16 | frame_sample | 1024 | default | stim | µs/shot | 3.877966 | 3.874828 |
| rot-d11 | 16 | frame_sample | 1024 | packed | sdim | µs/shot | 0.7910132 | 0.778706 |
| rot-d11 | 16 | frame_sample | 1024 | packed | stim | µs/shot | 4.040617 | 3.688464 |
| rot-d11 | 16 | frame_sample | 1024 | packed | xtim | µs/shot | 1.620312 | 1.629379 |
| rot-d11 | 16 | frame_sample | 65536 | default | sdim | µs/shot | 0.3566361 | 0.3479557 |
| rot-d11 | 16 | frame_sample | 65536 | default | stim | µs/shot | 4.435866 | 4.454323 |
| rot-d11 | 16 | frame_sample | 65536 | packed | sdim | µs/shot | 0.3321956 | 0.3275964 |
| rot-d11 | 16 | frame_sample | 65536 | packed | stim | µs/shot | 5.345804 | 5.165777 |
| rot-d11 | 16 | frame_sample | 65536 | packed | xtim | µs/shot | 0.03983351 | 0.04092825 |
| rot-d11 | 4 | decode | 1024 | — | pymatching | µs/shot | 5.062442 | 5.092875 |
| rot-d11 | 4 | decode | 1024 | — | sdim | µs/shot | 1.992949 | 2.009458 |
| rot-d11 | 4 | decode | 65536 | — | pymatching | µs/shot | 5.173865 | 5.155583 |
| rot-d11 | 4 | decode | 65536 | — | sdim | µs/shot | 1.922611 | 1.942558 |
| rot-d11 | 4 | decoder_setup | — | — | pymatching | µs/call | 26064.02 | 25782.48 |
| rot-d11 | 4 | decoder_setup | — | — | sdim | µs/call | 4724.291 | 4733.106 |
| rot-d11 | 4 | dem_sample | 1024 | default | sdim | µs/shot | 0.3892936 | 0.3942116 |
| rot-d11 | 4 | dem_sample | 1024 | default | stim | µs/shot | 5.817554 | 5.568141 |
| rot-d11 | 4 | dem_sample | 1024 | packed | sdim | µs/shot | 0.3617691 | 0.3638986 |
| rot-d11 | 4 | dem_sample | 1024 | packed | stim | µs/shot | 5.434348 | 5.369039 |
| rot-d11 | 4 | dem_sample | 1024 | packed | xtim | µs/shot | 0.2111635 | 0.2130605 |
| rot-d11 | 4 | dem_sample | 65536 | default | sdim | µs/shot | 0.13751 | 0.1392161 |
| rot-d11 | 4 | dem_sample | 65536 | default | stim | µs/shot | 4.667644 | 4.525784 |
| rot-d11 | 4 | dem_sample | 65536 | packed | sdim | µs/shot | 0.09322491 | 0.09276155 |
| rot-d11 | 4 | dem_sample | 65536 | packed | stim | µs/shot | 5.422483 | 5.380716 |
| rot-d11 | 4 | dem_sample | 65536 | packed | xtim | µs/shot | 0.05348852 | 0.05356761 |
| rot-d11 | 4 | frame_sample | 1024 | default | sdim | µs/shot | 0.7947524 | 0.7975601 |
| rot-d11 | 4 | frame_sample | 1024 | default | stim | µs/shot | 3.812298 | 3.832549 |
| rot-d11 | 4 | frame_sample | 1024 | packed | sdim | µs/shot | 0.784718 | 0.7915699 |
| rot-d11 | 4 | frame_sample | 1024 | packed | stim | µs/shot | 3.672657 | 3.604483 |
| rot-d11 | 4 | frame_sample | 1024 | packed | xtim | µs/shot | 1.193493 | 1.142943 |
| rot-d11 | 4 | frame_sample | 65536 | default | sdim | µs/shot | 0.3499021 | 0.350948 |
| rot-d11 | 4 | frame_sample | 65536 | default | stim | µs/shot | 4.376536 | 4.396199 |
| rot-d11 | 4 | frame_sample | 65536 | packed | sdim | µs/shot | 0.3299311 | 0.3319169 |
| rot-d11 | 4 | frame_sample | 65536 | packed | stim | µs/shot | 5.19423 | 5.148436 |
| rot-d11 | 4 | frame_sample | 65536 | packed | xtim | µs/shot | 0.1260403 | 0.1261323 |
| rot-d11 | 64 | decode | 1024 | — | pymatching | µs/shot | 5.027053 | 5.038288 |
| rot-d11 | 64 | decode | 1024 | — | sdim | µs/shot | 2.0133 | 1.988291 |
| rot-d11 | 64 | decode | 65536 | — | pymatching | µs/shot | 5.114258 | 5.132226 |
| rot-d11 | 64 | decode | 65536 | — | sdim | µs/shot | 1.924532 | 1.922831 |
| rot-d11 | 64 | decoder_setup | — | — | pymatching | µs/call | 25951.17 | 25900.71 |
| rot-d11 | 64 | decoder_setup | — | — | sdim | µs/call | 4747.029 | 4691.697 |
| rot-d11 | 64 | dem_sample | 1024 | default | sdim | µs/shot | 0.4022785 | 0.4145053 |
| rot-d11 | 64 | dem_sample | 1024 | default | stim | µs/shot | 5.556083 | 5.568147 |
| rot-d11 | 64 | dem_sample | 1024 | packed | sdim | µs/shot | 0.3568882 | 0.3607619 |
| rot-d11 | 64 | dem_sample | 1024 | packed | stim | µs/shot | 5.397232 | 5.372069 |
| rot-d11 | 64 | dem_sample | 1024 | packed | xtim | µs/shot | 0.2412162 | 0.2336563 |
| rot-d11 | 64 | dem_sample | 65536 | default | sdim | µs/shot | 0.203768 | 0.2036178 |
| rot-d11 | 64 | dem_sample | 65536 | default | stim | µs/shot | 4.521522 | 4.534469 |
| rot-d11 | 64 | dem_sample | 65536 | packed | sdim | µs/shot | 0.1785077 | 0.1785986 |
| rot-d11 | 64 | dem_sample | 65536 | packed | stim | µs/shot | 5.269823 | 5.272843 |
| rot-d11 | 64 | dem_sample | 65536 | packed | xtim | µs/shot | 0.0120735 | 0.01201686 |
| rot-d11 | 64 | frame_sample | 1024 | default | sdim | µs/shot | 0.7922413 | 0.7915189 |
| rot-d11 | 64 | frame_sample | 1024 | default | stim | µs/shot | 3.796251 | 3.805737 |
| rot-d11 | 64 | frame_sample | 1024 | packed | sdim | µs/shot | 0.7774564 | 0.7815805 |
| rot-d11 | 64 | frame_sample | 1024 | packed | stim | µs/shot | 4.029124 | 3.621659 |
| rot-d11 | 64 | frame_sample | 1024 | packed | xtim | µs/shot | 2.070406 | 2.15446 |
| rot-d11 | 64 | frame_sample | 65536 | default | sdim | µs/shot | 0.3476357 | 0.3491684 |
| rot-d11 | 64 | frame_sample | 65536 | default | stim | µs/shot | 4.351034 | 4.383755 |
| rot-d11 | 64 | frame_sample | 65536 | packed | sdim | µs/shot | 0.3272669 | 0.3286687 |
| rot-d11 | 64 | frame_sample | 65536 | packed | stim | µs/shot | 5.074259 | 5.100785 |
| rot-d11 | 64 | frame_sample | 65536 | packed | xtim | µs/shot | 0.04143054 | 0.03920738 |
| rot-d5 | 1 | decode | 1024 | — | pymatching | µs/shot | 0.359148 | 0.3598562 |
| rot-d5 | 1 | decode | 1024 | — | sdim | µs/shot | 0.4139822 | 0.4051356 |
| rot-d5 | 1 | decode | 65536 | — | pymatching | µs/shot | 0.3608201 | 0.3631391 |
| rot-d5 | 1 | decode | 65536 | — | sdim | µs/shot | 0.1207836 | 0.1210426 |
| rot-d5 | 1 | decoder_setup | — | — | pymatching | µs/call | 1848.051 | 1875.795 |
| rot-d5 | 1 | decoder_setup | — | — | sdim | µs/call | 504.0384 | 498.7708 |
| rot-d5 | 1 | dem_sample | 1024 | default | sdim | µs/shot | 0.04304977 | 0.04357203 |
| rot-d5 | 1 | dem_sample | 1024 | default | stim | µs/shot | 0.4594779 | 0.462646 |
| rot-d5 | 1 | dem_sample | 1024 | packed | sdim | µs/shot | 0.03832941 | 0.03860644 |
| rot-d5 | 1 | dem_sample | 1024 | packed | stim | µs/shot | 0.4579807 | 0.4572398 |
| rot-d5 | 1 | dem_sample | 1024 | packed | xtim | µs/shot | 0.0226107 | 0.02244525 |
| rot-d5 | 1 | dem_sample | 65536 | default | sdim | µs/shot | 0.03378768 | 0.03377153 |
| rot-d5 | 1 | dem_sample | 65536 | default | stim | µs/shot | 0.3425188 | 0.3446065 |
| rot-d5 | 1 | dem_sample | 65536 | packed | sdim | µs/shot | 0.02851702 | 0.02852864 |
| rot-d5 | 1 | dem_sample | 65536 | packed | stim | µs/shot | 0.3949482 | 0.3939935 |
| rot-d5 | 1 | dem_sample | 65536 | packed | xtim | µs/shot | 0.02082132 | 0.02077824 |
| rot-d5 | 1 | frame_sample | 1024 | default | sdim | µs/shot | 0.1683801 | 0.1702936 |
| rot-d5 | 1 | frame_sample | 1024 | default | stim | µs/shot | 0.3540325 | 0.352593 |
| rot-d5 | 1 | frame_sample | 1024 | packed | sdim | µs/shot | 0.1486461 | 0.1563309 |
| rot-d5 | 1 | frame_sample | 1024 | packed | stim | µs/shot | 0.3499828 | 0.3500637 |
| rot-d5 | 1 | frame_sample | 1024 | packed | xtim | µs/shot | 0.08062693 | 0.08106611 |
| rot-d5 | 1 | frame_sample | 65536 | default | sdim | µs/shot | 0.03601704 | 0.03644302 |
| rot-d5 | 1 | frame_sample | 65536 | default | stim | µs/shot | 0.3517106 | 0.3489743 |
| rot-d5 | 1 | frame_sample | 65536 | packed | sdim | µs/shot | 0.03419376 | 0.03473686 |
| rot-d5 | 1 | frame_sample | 65536 | packed | stim | µs/shot | 0.3988165 | 0.3980522 |
| rot-d5 | 1 | frame_sample | 65536 | packed | xtim | µs/shot | 0.04087115 | 0.04105468 |
| rot-d5 | 16 | decode | 1024 | — | pymatching | µs/shot | 0.3694374 | 0.3673322 |
| rot-d5 | 16 | decode | 1024 | — | sdim | µs/shot | 0.4431621 | 0.4070387 |
| rot-d5 | 16 | decode | 65536 | — | pymatching | µs/shot | 0.3700464 | 0.3718654 |
| rot-d5 | 16 | decode | 65536 | — | sdim | µs/shot | 0.1242568 | 0.1209452 |
| rot-d5 | 16 | decoder_setup | — | — | pymatching | µs/call | 1882.29 | 1894.149 |
| rot-d5 | 16 | decoder_setup | — | — | sdim | µs/call | 521.5206 | 501.3335 |
| rot-d5 | 16 | dem_sample | 1024 | default | sdim | µs/shot | 0.04704723 | 0.04847522 |
| rot-d5 | 16 | dem_sample | 1024 | default | stim | µs/shot | 0.4716275 | 0.4674601 |
| rot-d5 | 16 | dem_sample | 1024 | packed | sdim | µs/shot | 0.03878103 | 0.03884533 |
| rot-d5 | 16 | dem_sample | 1024 | packed | stim | µs/shot | 0.4654813 | 0.4620649 |
| rot-d5 | 16 | dem_sample | 1024 | packed | xtim | µs/shot | 0.0249328 | 0.02493356 |
| rot-d5 | 16 | dem_sample | 65536 | default | sdim | µs/shot | 0.05906753 | 0.05875734 |
| rot-d5 | 16 | dem_sample | 65536 | default | stim | µs/shot | 0.3485108 | 0.3443906 |
| rot-d5 | 16 | dem_sample | 65536 | packed | sdim | µs/shot | 0.04619177 | 0.04631136 |
| rot-d5 | 16 | dem_sample | 65536 | packed | stim | µs/shot | 0.4045533 | 0.3971687 |
| rot-d5 | 16 | dem_sample | 65536 | packed | xtim | µs/shot | 0.002110089 | 0.00206918 |
| rot-d5 | 16 | frame_sample | 1024 | default | sdim | µs/shot | 0.1708033 | 0.1721032 |
| rot-d5 | 16 | frame_sample | 1024 | default | stim | µs/shot | 0.3654389 | 0.357823 |
| rot-d5 | 16 | frame_sample | 1024 | packed | sdim | µs/shot | 0.151952 | 0.1519622 |
| rot-d5 | 16 | frame_sample | 1024 | packed | stim | µs/shot | 0.3583842 | 0.3920585 |
| rot-d5 | 16 | frame_sample | 1024 | packed | xtim | µs/shot | 0.1798067 | 0.1804538 |
| rot-d5 | 16 | frame_sample | 65536 | default | sdim | µs/shot | 0.0372385 | 0.03638256 |
| rot-d5 | 16 | frame_sample | 65536 | default | stim | µs/shot | 0.3557253 | 0.3584734 |
| rot-d5 | 16 | frame_sample | 65536 | packed | sdim | µs/shot | 0.03522335 | 0.03465693 |
| rot-d5 | 16 | frame_sample | 65536 | packed | stim | µs/shot | 0.4075123 | 0.4006007 |
| rot-d5 | 16 | frame_sample | 65536 | packed | xtim | µs/shot | 0.006318927 | 0.006284047 |
| rot-d5 | 4 | decode | 1024 | — | pymatching | µs/shot | 0.3637485 | 0.3623259 |
| rot-d5 | 4 | decode | 1024 | — | sdim | µs/shot | 0.4144982 | 0.4123733 |
| rot-d5 | 4 | decode | 65536 | — | pymatching | µs/shot | 0.3691124 | 0.3617614 |
| rot-d5 | 4 | decode | 65536 | — | sdim | µs/shot | 0.1206067 | 0.1208168 |
| rot-d5 | 4 | decoder_setup | — | — | pymatching | µs/call | 1877.399 | 1871.063 |
| rot-d5 | 4 | decoder_setup | — | — | sdim | µs/call | 505.988 | 510.2241 |
| rot-d5 | 4 | dem_sample | 1024 | default | sdim | µs/shot | 0.04343778 | 0.04313499 |
| rot-d5 | 4 | dem_sample | 1024 | default | stim | µs/shot | 0.4723406 | 0.4701151 |
| rot-d5 | 4 | dem_sample | 1024 | packed | sdim | µs/shot | 0.03840265 | 0.03871285 |
| rot-d5 | 4 | dem_sample | 1024 | packed | stim | µs/shot | 0.464935 | 0.4591799 |
| rot-d5 | 4 | dem_sample | 1024 | packed | xtim | µs/shot | 0.02250851 | 0.02245161 |
| rot-d5 | 4 | dem_sample | 65536 | default | sdim | µs/shot | 0.0145856 | 0.01451617 |
| rot-d5 | 4 | dem_sample | 65536 | default | stim | µs/shot | 0.3480221 | 0.3460549 |
| rot-d5 | 4 | dem_sample | 65536 | packed | sdim | µs/shot | 0.01183943 | 0.011902 |
| rot-d5 | 4 | dem_sample | 65536 | packed | stim | µs/shot | 0.4101772 | 0.3972709 |
| rot-d5 | 4 | dem_sample | 65536 | packed | xtim | µs/shot | 0.005526221 | 0.005465373 |
| rot-d5 | 4 | frame_sample | 1024 | default | sdim | µs/shot | 0.168222 | 0.1670198 |
| rot-d5 | 4 | frame_sample | 1024 | default | stim | µs/shot | 0.3589171 | 0.3623303 |
| rot-d5 | 4 | frame_sample | 1024 | packed | sdim | µs/shot | 0.1496078 | 0.1470959 |
| rot-d5 | 4 | frame_sample | 1024 | packed | stim | µs/shot | 0.3533523 | 0.3512678 |
| rot-d5 | 4 | frame_sample | 1024 | packed | xtim | µs/shot | 0.1307882 | 0.1291837 |
| rot-d5 | 4 | frame_sample | 65536 | default | sdim | µs/shot | 0.0360403 | 0.03598778 |
| rot-d5 | 4 | frame_sample | 65536 | default | stim | µs/shot | 0.3571955 | 0.3521855 |
| rot-d5 | 4 | frame_sample | 65536 | packed | sdim | µs/shot | 0.03421292 | 0.03419677 |
| rot-d5 | 4 | frame_sample | 65536 | packed | stim | µs/shot | 0.4029489 | 0.3977959 |
| rot-d5 | 4 | frame_sample | 65536 | packed | xtim | µs/shot | 0.01564306 | 0.01567468 |
| rot-d5 | 64 | decode | 1024 | — | pymatching | µs/shot | 0.3629127 | 0.3628929 |
| rot-d5 | 64 | decode | 1024 | — | sdim | µs/shot | 0.4155358 | 0.3922465 |
| rot-d5 | 64 | decode | 65536 | — | pymatching | µs/shot | 0.3631401 | 0.3651089 |
| rot-d5 | 64 | decode | 65536 | — | sdim | µs/shot | 0.1210037 | 0.1214261 |
| rot-d5 | 64 | decoder_setup | — | — | pymatching | µs/call | 1856.261 | 1871.108 |
| rot-d5 | 64 | decoder_setup | — | — | sdim | µs/call | 502.978 | 511.461 |
| rot-d5 | 64 | dem_sample | 1024 | default | sdim | µs/shot | 0.04555963 | 0.0466662 |
| rot-d5 | 64 | dem_sample | 1024 | default | stim | µs/shot | 0.4631385 | 0.4620811 |
| rot-d5 | 64 | dem_sample | 1024 | packed | sdim | µs/shot | 0.03880872 | 0.03894268 |
| rot-d5 | 64 | dem_sample | 1024 | packed | stim | µs/shot | 0.4601877 | 0.4585677 |
| rot-d5 | 64 | dem_sample | 1024 | packed | xtim | µs/shot | 0.02546891 | 0.02488136 |
| rot-d5 | 64 | dem_sample | 65536 | default | sdim | µs/shot | 0.1368083 | 0.1351326 |
| rot-d5 | 64 | dem_sample | 65536 | default | stim | µs/shot | 0.34576 | 0.3440809 |
| rot-d5 | 64 | dem_sample | 65536 | packed | sdim | µs/shot | 0.1220922 | 0.125664 |
| rot-d5 | 64 | dem_sample | 65536 | packed | stim | µs/shot | 0.3917809 | 0.3911016 |
| rot-d5 | 64 | dem_sample | 65536 | packed | xtim | µs/shot | 0.003891699 | 0.00412032 |
| rot-d5 | 64 | frame_sample | 1024 | default | sdim | µs/shot | 0.1672951 | 0.1669095 |
| rot-d5 | 64 | frame_sample | 1024 | default | stim | µs/shot | 0.3518175 | 0.3527006 |
| rot-d5 | 64 | frame_sample | 1024 | packed | sdim | µs/shot | 0.1474687 | 0.1486247 |
| rot-d5 | 64 | frame_sample | 1024 | packed | stim | µs/shot | 0.366159 | 0.3930823 |
| rot-d5 | 64 | frame_sample | 1024 | packed | xtim | µs/shot | 0.3162906 | 0.3258788 |
| rot-d5 | 64 | frame_sample | 65536 | default | sdim | µs/shot | 0.03589431 | 0.03622614 |
| rot-d5 | 64 | frame_sample | 65536 | default | stim | µs/shot | 0.3500744 | 0.3500116 |
| rot-d5 | 64 | frame_sample | 65536 | packed | sdim | µs/shot | 0.03413334 | 0.03437977 |
| rot-d5 | 64 | frame_sample | 65536 | packed | stim | µs/shot | 0.3994527 | 0.4008256 |
| rot-d5 | 64 | frame_sample | 65536 | packed | xtim | µs/shot | 0.00721399 | 0.006984784 |

## Comparison with each tool

The verdict uses unrounded times in both orders. A tie includes cases that switched order.

| Threads | Tool | Faster | Tie | Slower | No SDIM time | One order |
|---:|---|---:|---:|---:|---:|---:|
| 1 | pymatching | 5 | 0 | 1 | 0 | 0 |
| 1 | stim | 16 | 0 | 0 | 0 | 0 |
| 1 | xtim | 3 | 1 | 12 | 0 | 0 |
| 4 | pymatching | 5 | 0 | 1 | 0 | 0 |
| 4 | stim | 16 | 0 | 0 | 0 | 0 |
| 4 | xtim | 2 | 0 | 14 | 0 | 0 |
| 16 | pymatching | 5 | 0 | 1 | 0 | 0 |
| 16 | stim | 16 | 0 | 0 | 0 | 0 |
| 16 | xtim | 4 | 0 | 12 | 0 | 0 |
| 64 | pymatching | 5 | 0 | 1 | 0 | 0 |
| 64 | stim | 16 | 0 | 0 | 0 | 0 |
| 64 | xtim | 4 | 0 | 12 | 0 | 0 |
