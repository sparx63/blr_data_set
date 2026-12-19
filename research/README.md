# Research papers

This folder holds the research papers collected for Beyond the Canopy, the Ooty Hacks 2026 biodiversity discovery project in this repository.

The project identifies known species from wildlife audio and camera-trap images, separates noise, flags unfamiliar observations, clusters unknown patterns, and ranks observations for scientific review. The papers below are the literature behind that design: passive acoustic monitoring, bird and animal sound recognition, noise handling, camera-trap detection, and related ecological modelling.

The PDF files are in [`papers/`](papers/). Two duplicate downloads from the original archive were dropped. Each paper remains under its original publisher license and is stored here as a project reference.

## What this literature is for

Beyond the Canopy has to do four things with messy field recordings and images:

1. Detect that an animal is present.
2. Name a known species when the evidence supports it.
3. Refuse to force a label when the observation is unfamiliar or noisy.
4. Leave a reviewable record for a scientist.

The core papers cover those steps. A smaller group of papers in the same upload sits outside the Nilgiris wildlife pipeline; they are listed at the end so the archive stays complete.

## Core papers for this project

### Passive acoustic monitoring

**[Effective ecological monitoring using passive acoustic sensors: Recommendations for conservation practitioners](papers/2024-teixeira-pam-conservation-recommendations.pdf)**  
Teixeira, Roe, van Rensburg, Linke, McDonald, Tucker, and Fuller. *Conservation Science and Practice*, 2024. DOI: [10.1111/csp2.13132](https://doi.org/10.1111/csp2.13132)

A planning guide for acoustic surveys. Recording sound is not enough: a useful program needs clear questions, target signals, sensor placement, a justified schedule, and attention to noise, privacy, and disturbance. This is the field-protocol paper for any later Ooty or Nilgiris recorder deployment.

**[Advancements in preprocessing, detection and classification techniques for ecoacoustic data: A comprehensive review for large-scale Passive Acoustic Monitoring](papers/2024-napier-ecoacoustic-pam-review.pdf)**  
Napier, Ahn, Allen-Ankins, Schwarzkopf, and Lee. *Expert Systems With Applications*, 2024. DOI: [10.1016/j.eswa.2024.124220](https://doi.org/10.1016/j.eswa.2024.124220)

A survey of computational ecoacoustics for large-scale PAM. It reviews preprocessing, visualisation, labelling, detection, and classification, and notes where each method fails when recordings become long, noisy, and geographically wide. Useful as the map of methods the audio pipeline can draw from.

**[Active or passive acoustic monitoring? Assessing methods to track anuran communities in tropical savanna wetlands](papers/2021-melo-anuran-passive-acoustic-monitoring.pdf)**  
Melo, Llusia, Bastos, and Signorelli. *Ecological Indicators*, 2021. DOI: [10.1016/j.ecolind.2021.108305](https://doi.org/10.1016/j.ecolind.2021.108305)

A year-round comparison of human call surveys and autonomous recorders for frogs in Brazilian savanna wetlands. Passive recorders found more species, including every species found by active search, especially when sampling ran across days and seasons. Supports using long unattended audio rather than short expert visits.

**[Limits to the accurate and generalizable use of soundscapes to monitor biodiversity](papers/2023-sethi-soundscape-biodiversity-limits.pdf)**  
Sethi, Bick, Ewers, Klinck, Ramesh, Tuanmu, and Coomes. *Nature Ecology & Evolution*, 2023. DOI: [10.1038/s41559-023-02148-z](https://doi.org/10.1038/s41559-023-02148-z)

A caution paper. Across 8,023 recordings paired with bird point counts, neither acoustic indices nor machine-learning models predicted species richness across ecosystems. Soundscape *change* did track community change. The project should treat acoustic indices as supporting evidence, not as a standalone biodiversity score.

### Bird and animal sound recognition

**[BirdNET: A deep learning solution for avian diversity monitoring](papers/2021-kahl-birdnet.pdf)**  
Kahl, Wood, Eibl, and Klinck. *Ecological Informatics*, 2021. DOI: [10.1016/j.ecoinf.2021.101236](https://doi.org/10.1016/j.ecoinf.2021.101236)

The original BirdNET paper. A residual network trained to identify 984 North American and European bird species from sound, tested on single-species clips, annotated soundscapes, and long field recordings. Domain-specific augmentation was needed for noisy audio. This is the reference model for automated bird identification.

**[A global assessment of BirdNET performance: Differences among continents, biomes, and species](papers/2026-funosas-birdnet-global-assessment.pdf)**  
Funosas, Sebastián-González, and coauthors. *Ecological Indicators*, 2026. DOI: [10.1016/j.ecolind.2025.114550](https://doi.org/10.1016/j.ecolind.2025.114550)

A worldwide BirdNET evaluation on 4,224 expert-annotated minutes from 67 sites. Precision stayed fairly high across continents and biomes. Recall was lower and uneven. Predictive power was weakest in Africa and Asia. Confidence thresholds that work in one region or for one species do not transfer cleanly. Directly relevant to using BirdNET on Western Ghats or Nilgiris recordings.

**[Deep learning for detection of bird vocalisations](papers/2016-potamitis-bird-vocalisation-detection.pdf)**  
Potamitis. 2016 preprint, [arXiv:1609.08408](https://arxiv.org/abs/1609.08408)

A deep autoencoder that maps a field spectrogram to a mask around bird vocalisations and suppresses other sources. Aimed at scanning long, noisy recordings with little human review. An early detection-before-classification design.

**[Joint Detection and Classification Convolutional Neural Network on Weakly Labelled Bird Audio Detection](papers/2017-kong-joint-bird-audio-detection.pdf)**  
Kong, Xu, and Plumbley. *EUSIPCO*, 2017. DOI: [10.23919/EUSIPCO.2017.8081509](https://doi.org/10.23919/EUSIPCO.2017.8081509)

Bird audio detection when clips are labelled only as bird or not-bird, without timestamps. A joint detection-and-classification CNN predicts both the clip label and the event times. Denoising hurt CNN accuracy in their tests. Relevant to weakly labelled public audio such as ESC-50.

**[Bioacoustic classification of avian calls from raw sound waveforms with an open-source deep learning architecture](papers/2021-bravo-sincnet-bird-calls.pdf)**  
Bravo Sanchez, Hossain, English, and Moore. *Scientific Reports*, 2021. DOI: [10.1038/s41598-021-95076-6](https://doi.org/10.1038/s41598-021-95076-6)

Tests SincNet, which learns filters from the raw waveform instead of a hand-built spectrogram, on the NIPS4Bplus bird dataset. Accuracy was comparable to feature-based methods after tuning, with a simpler input pipeline. Useful if the project wants to compare waveform models against spectrogram models.

**[animal2vec and MeerKAT: A self-supervised transformer for rare-event raw audio input and a large-scale reference dataset for bioacoustics](papers/2025-schafer-zimmermann-animal2vec-meerkat.pdf)**  
Schäfer-Zimmermann and coauthors. *Methods in Ecology and Evolution*, 2025/2026. DOI: [10.1111/2041-210X.70218](https://doi.org/10.1111/2041-210X.70218)

A self-supervised transformer for sparse animal vocalisations, plus MeerKAT, a millisecond-labelled meerkat audio corpus. The model learns from unlabelled audio, then fine-tunes on few labels, and also improves on NIPS4Bplus birdsong. Matches the project's need to handle rare or unfamiliar calls without a large labelled set.

### Noise, separation, and robust detection

**[Robust sound event detection in bioacoustic sensor networks](papers/2019-lostanlen-birdvoxdetect.pdf)**  
Lostanlen, Salamon, Farnsworth, Kelling, and Bello. 2019. [arXiv:1905.08352](https://arxiv.org/abs/1905.08352)

Detects nocturnal bird flight calls across a six-recorder network with uneven background noise. Per-channel energy normalisation and a context-adaptive output layer reduce overfitting to time of day and recorder location. Released as BirdVoxDetect. Relevant to multi-site Nilgiris audio where each recorder hears a different noise floor.

**[Wind-robust sound event detection and denoising for bioacoustics](papers/2021-juodakis-wind-robust-bioacoustics.pdf)**  
Juodakis and Marsland. 2021. [arXiv:2110.05632](https://arxiv.org/abs/2110.05632)

Wind causes short energy bursts that fool band-limited detectors. The paper estimates that transient noise on a wavelet packet representation, then applies spectral subtraction so ordinary detectors can run. Hill-station recordings around Ooty are exposed to wind, so this is a practical preprocessing reference.

**[Semiautomated generation of species-specific training data from large, unlabeled acoustic datasets for deep supervised birdsong isolation](papers/2024-sasek-site-specific-birdsong-separation.pdf)**  
Sasek, Allison, Contina, Knobles, Wilson, and Keitt. *PeerJ*, 2024. DOI: [10.7717/peerj.17854](https://doi.org/10.7717/peerj.17854)

Builds site-specific source-separation training data from local birdsong and local background audio. Separating the target song before classification improved isolation metrics and later tasks such as feature labelling and simulated trilateration. A recipe for cleaning a recorder's own noise before species ID.

**[Spiny Lobster Sound Identification Based on Blind Source Separation (BSS) for Passive Acoustic Monitoring (PAM)](papers/2021-hadi-spiny-lobster-pam.pdf)**  
Hadi, Ramli, and Hassan. *Procedia Computer Science*, 2021. DOI: [10.1016/j.procs.2021.09.227](https://doi.org/10.1016/j.procs.2021.09.227)

Uses blind source separation to pull a target biological sound out of a mixed underwater recording, then feeds the separated signal to PAM. The species is marine, but the problem is the same as terrestrial PAM: mixed soundscapes, one target of interest.

### Camera traps and visual wildlife detection

**[Automatically identifying, counting, and describing wild animals in camera-trap images with deep learning](papers/2017-norouzzadeh-snapshot-serengeti.pdf)**  
Norouzzadeh, Nguyen, Kosmala, Swanson, Palmer, Packer, and Clune. 2017. [arXiv:1703.05830](https://arxiv.org/abs/1703.05830)

Deep networks identify, count, and describe behaviour for 48 species in 3.2 million Snapshot Serengeti images. High-confidence predictions matched volunteer labels and could automate most of the archive. The baseline argument for automatic camera-trap labelling.

**[Human vs. machine: Detecting wildlife in camera trap images](papers/2022-leorna-megadetector-camera-traps.pdf)**  
Leorna and Brinkman. *Ecological Informatics*, 2022. DOI: [10.1016/j.ecoinf.2022.101876](https://doi.org/10.1016/j.ecoinf.2022.101876)

Tests Microsoft MegaDetector on Arctic camera-trap images. Animal presence was reliable on motion-triggered frames (at least 94.6% accuracy) and poor on time-lapse frames (at most 61.6%). Small or distant animals were the usual misses. Useful when deciding whether to trust an empty-image filter.

**[DeepWILD: Wildlife Identification, Localisation and estimation on camera trap videos using Deep learning](papers/2023-simoes-deepwild-camera-trap-video.pdf)**  
Simões, Bouveyron, and Precioso. *Ecological Informatics*, 2023. Author manuscript. DOI: [10.1016/j.ecoinf.2023.102095](https://doi.org/10.1016/j.ecoinf.2023.102095)

A three-step video pipeline: MegaDetector boxes, a Faster R-CNN classifier for 13 classes, then a count from the maximum number of boxes. Built to skip empty or human-only clips and estimate how many animals are present.

**[Addressing significant challenges for animal detection in camera trap images: a novel deep learning-based approach](papers/2025-mulero-pazmany-camera-trap-expert-models.pdf)**  
Mulero-Pázmány and coauthors. *Scientific Reports*, 2025. DOI: [10.1038/s41598-025-90249-z](https://doi.org/10.1038/s41598-025-90249-z)

A two-stage detector for 1.3 million images from 91 cameras and 24 mammal species. A global model first finds animals; similar-looking species are then sent to expert models. Transfer learning starts from MegaDetectorV5. Reported F1 is 96.2% on the held-out test. Addresses class imbalance, look-alike species, and background shift, which are the same failure modes as a new Nilgiris camera site.

**[Multiobject Tracking of Wildlife in Videos Using Few-Shot Learning](papers/2022-feng-few-shot-wildlife-tracking.pdf)**  
Feng and Xiao. *Animals*, 2022. DOI: [10.3390/ani12091223](https://doi.org/10.3390/ani12091223)

Tracking-by-detection for camera-trap and field video when only a few examples of a species exist. A trajectory module repairs missed and false detections across frames. Relevant to rare or poorly sampled species.

**[BioCLIP 2: Emergent Properties from Scaling Hierarchical Contrastive Learning](papers/2025-gu-bioclip2.pdf)**  
Gu, Stevens, Campolongo, and coauthors. 2025. [arXiv:2505.23883](https://arxiv.org/abs/2505.23883)

A biological vision foundation model trained on TREEOFLIFE-200M, 214 million organism images, to tell species apart. The embedding space also organises ecological traits and within-species variation such as life stage and sex. A candidate encoder for camera-trap images and for clustering unfamiliar observations.

## Other papers in the uploaded set

These files were in the same archive. They are kept so the collection matches what was uploaded. They are not part of the Beyond the Canopy audio or camera-trap pipeline.

**[PermaBN: A Bayesian Network framework to help predict permafrost thaw in the Arctic](papers/2022-beall-permabn-permafrost.pdf)**  
Beall, Loisel, and Medina-Cetina. *Ecological Informatics*, 2022. DOI: [10.1016/j.ecoinf.2022.101601](https://doi.org/10.1016/j.ecoinf.2022.101601)

A Bayesian network for Arctic permafrost thaw depth that combines observations, model output, and expert judgement under uncertainty.

**[Simulating productivity changes of epipelagic, mesopelagic, and bathypelagic taxa using a depth-resolved, end-to-end food web model for the oceanic Gulf of Mexico](papers/2024-calhoun-grosch-gulf-of-mexico-food-web.pdf)**  
Calhoun-Grosch and coauthors. *Ecological Modelling*, 2024. DOI: [10.1016/j.ecolmodel.2024.110623](https://doi.org/10.1016/j.ecolmodel.2024.110623)

A depth-resolved ECOTRAN food-web model of the oceanic Gulf of Mexico, built with biomass data collected after the Deepwater Horizon spill.

**[Using mobile-based augmented reality and object detection for real-time Abalone growth monitoring](papers/2023-napier-abalone-ar-monitoring.pdf)**  
Napier and Lee. *Computers and Electronics in Agriculture*, 2023. DOI: [10.1016/j.compag.2023.107744](https://doi.org/10.1016/j.compag.2023.107744)

A phone tool that detects, counts, and measures farmed abalone with object detection and augmented reality.

**[Quantification and forecasting of regional commercial traffic volumes based on aggregated national data](papers/2024-hensel-commercial-traffic-forecasting.pdf)**  
Hensel, Grajewski, Matteis, and Liedtke. *Transportation Research Procedia*, 2024. DOI: [10.1016/j.trpro.2024.02.034](https://doi.org/10.1016/j.trpro.2024.02.034)

A transport-planning method that estimates and forecasts regional commercial traffic from aggregated national figures, applied to the Munich Metropolitan Region.

## How to read this set with the rest of the repository

- Project overview: [`../README.md`](../README.md)
- Nilgiris biodiversity sources: [`../catalog/README.md`](../catalog/README.md)
- Working audio and image pipeline: `src/run_pipeline.py`

The papers do not replace the frozen demo splits or the public working datasets. They explain why the pipeline separates noise, withholds uncertain labels, and keeps a human review step.
