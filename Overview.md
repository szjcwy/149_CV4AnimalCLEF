# Overview
This challenge focuses on identifying individual animals through image-based re-identification in a realistic, field-style setup. Instead of only matching images within a closed catalog, the goal combines lookup + discovery: use the provided identity database (for selected species) when possible, and group the remaining test images into individuals when they do not match any known identity. In other words, you must handle both known individuals and new individuals in the test set. The competition follows a discovery setting in the sense that many test individuals are not present in training, and the task includes assigning new images to previously unseen identities.

For training / database, we provide images (with identities) for three species: 🐆 Lynx lynx, 🦎 Salamandra salamandra, and 🐢 Caretta caretta. Participants may also boost performance by leveraging the WildlifeReID-10k dataset, available via the WildlifeDatasets library.
The test set consists of images from four species: 🐆 Lynx lynx, 🦎 Salamandra salamandra, 🐢 Caretta caretta, and 🐉 Phrynosoma cornutum. For the first three species, some test images may correspond to known individuals from the provided database, while others will be new individuals that must be discovered and grouped.
Submissions will be evaluated using the Adjusted Rand Index (ARI), which measures agreement between predicted groupings and ground truth. ARI penalizes both over-clustering (splitting one individual into multiple groups) and under-clustering (merging different individuals into the same group).

## Start

7 days ago
Close
3 months to go
Timeline
December 2025: Registration opens for all LifeCLEF challenges ❗Required for each team❗
4 Feb 2026: Competition Start
30 April 2026: Competition Deadline
28 May 2026: Deadline for submission of working note papers by participants [CEUR-WS proceedings]
30 June 2026: Notification of acceptance - working note papers [CEUR-WS proceedings].
6 July 2026: Camera-ready deadline for working note papers.
21-24 Sept 2026: CLEF 2026 Jena - Germany.
All deadlines are at 11:59 PM CET of the corresponding day unless otherwise stated.

The competition organizers reserve the right to update the contest timeline if they deem it necessary.

## Competition Description
Motivation
Being able to tell which individual animal is which supports a lot of real wildlife work—estimating population size, tracking movement, and studying behavior—because it links photos back to the same animal over time. But as camera traps, drones, and citizen-science apps collect more images, manual matching doesn’t scale. The data grows much faster than the number of experts who can label it.

Many benchmarks focus on matching: given a photo, decide whether it belongs to one of the individuals already stored in a catalog (closed-set or open-set matching). In the field, that’s only part of the job. You also need discovery: when the catalog is incomplete (which is common), you must recognize when a photo shows a new individual and then group those new photos so each group corresponds to one animal that can be added to the database.

That’s what this competition targets. You will work in a realistic, multi-species setting where the test set includes both:

known individuals (for species with a provided identity database), and
new individuals that must be discovered and grouped.
This is challenging because the same animal can look very different across images (pose, lighting, viewpoint, aging, injuries), backgrounds can be cluttered, cameras and locations vary, and some individuals have many more images than others. The goal is to encourage methods that can help build and update animal ID databases with minimal manual work.

What will you learn?
You’ll learn the basics of animal re-identification with discovery—how to represent individuals, handle dataset shifts, and build a pipeline that can both match images to known identities and group images of new individuals. You’ll also learn how the results are scored using the Adjusted Rand Index (ARI), which rewards correct grouping and penalizes both splitting one individual into multiple groups and merging different individuals into the same group.

## Submission Format
Your submission must be a CSV with two columns:

image_id --> This must match the test-image metadata and must stay exactly as provided (same values and order) in sample_submission.csv.

cluster --> Your predicted identity label for each image. Cluster names must follow one of these patterns:

cluster_LynxID2025_???
cluster_SalamanderID2025_???
cluster_SeaTurtleID2022_???
cluster_TexasHornedLizards_???
Here ??? can be any identifier you choose (e.g., 0, 1, 2, …), as long as images you believe belong to the same individual share the same cluster name.

Example (header required):

image_id,cluster
3,cluster_LynxID2025_71
5,cluster_LynxID2025_0
12,cluster_LynxID2025_72
....

## Other Resources
Besides this Kaggle page, make sure to check these other resources:

Relevant tools and papers:

WildlifeReID-10k Dataset Paper
WildlifeDatasets, WildlifeTools, MegaDescriptor, WildFusion
Animal Identification with Independent Foreground and Background Modeling
Identification of individual Texas Horned Lizards

## CVPR26 and CLEF26 Context
This competition is held jointly as part of:

the LifeCLEF 2026 lab of the CLEF 2026 conference, and of
the FGVC13 workshop organized in conjunction with CVPR 2026 conference.
Being part of scientific research, the participants are encouraged to participate to both events. In particular, only participants who submitted a working note paper to LifeCLEF (see below) will be part of the officially published ranking used for scientific communication.

FGVC13 at CVPR 2026
This competition is part of the Fine-Grained Visual Categorization FGVC13 workshop at the Computer Vision and Pattern Recognition Conference CVPR 2026. The task results will be presented at the workshop, and the contribution of the winning team(s) will be highlighted. Attending the workshop is not required to participate in the competition.

CVPR 2026 will take place in Denver, USA, on June 3-7, 2025.

A list of the other FGVC13 competitions here.

LifeCLEF 2026 at CLEF 2026
LifeCLEF lab is part of the Conference and Labs of the Evaluation Forum (CLEF).
CLEF consists of independent peer-reviewed workshops on a broad range of challenges in multilingual and multimodal information access evaluation and benchmarking activities in various labs designed to test different aspects of mono and cross-language Information retrieval systems.
CLEF 2025 will take place in Jena, Germany, on September 21-24, 2026.
You can find more details on the CLEF 2026 website.