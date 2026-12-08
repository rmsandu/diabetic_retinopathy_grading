/**
 * Sources behind the workbench: the photos it shows, the data the model was trained on, the
 * network architecture, the grading scale and the benchmark the training followed. One list, used
 * by the site footer and the model page. Links checked 2026-12-08.
 */

export interface Citation {
  id: string;
  /** What this source is to us, e.g. "Photos in this workbench". */
  role: string;
  /** Short form for the footer. */
  short: string;
  /** Full reference. */
  text: string;
  links: { label: string; href: string }[];
}

export const CITATIONS: Citation[] = [
  {
    id: "idrid",
    role: "Photos in this workbench (external test set)",
    short: "IDRiD — Porwal et al., Data 2018",
    text:
      "Porwal P, Pachade S, Kamble R, et al. Indian Diabetic Retinopathy Image Dataset (IDRiD): " +
      "A Database for Diabetic Retinopathy Screening Research. Data. 2018;3(3):25.",
    links: [
      { label: "doi:10.3390/data3030025", href: "https://doi.org/10.3390/data3030025" },
      {
        label: "Copy used here: Zenodo 17219542 (CC BY 4.0)",
        href: "https://zenodo.org/records/17219542",
      },
    ],
  },
  {
    id: "swinv2",
    role: "Model architecture",
    short: "Swin Transformer V2 — Liu et al., CVPR 2022",
    text:
      "Liu Z, Hu H, Lin Y, et al. Swin Transformer V2: Scaling Up Capacity and Resolution. " +
      "IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR); 2022. " +
      "Pretrained checkpoint SwinV2-Tiny (ImageNet-1k, 256 × 256), fine-tuned here at 512 × 512.",
    links: [
      { label: "arXiv:2111.09883", href: "https://arxiv.org/abs/2111.09883" },
      {
        label: "microsoft/swinv2-tiny-patch4-window8-256",
        href: "https://huggingface.co/microsoft/swinv2-tiny-patch4-window8-256",
      },
    ],
  },
  {
    id: "eam",
    role: "Training data",
    short: "EyePACS + APTOS 2019 + Messidor (EAM)",
    text:
      "EAM unified dataset (EyePACS, APTOS 2019 and Messidor photographs, ICDR grades 0–4), Kaggle " +
      "ascanipek/eyepacs-aptos-messidor-diabetic-retinopathy, re-split by patient for this model. " +
      "Messidor: Decencière E, Zhang X, Cazuguel G, et al. Feedback on a publicly distributed image " +
      "database: the Messidor database. Image Anal Stereol. 2014;33(3):231–234.",
    links: [
      {
        label: "Kaggle dataset",
        href: "https://www.kaggle.com/datasets/ascanipek/eyepacs-aptos-messidor-diabetic-retinopathy",
      },
      {
        label: "EyePACS (Kaggle 2015)",
        href: "https://www.kaggle.com/c/diabetic-retinopathy-detection",
      },
      { label: "APTOS 2019", href: "https://www.kaggle.com/c/aptos2019-blindness-detection" },
      { label: "Messidor doi:10.5566/ias.1155", href: "https://doi.org/10.5566/ias.1155" },
    ],
  },
  {
    id: "icdr",
    role: "Grading scale",
    short: "ICDR scale — Wilkinson et al., Ophthalmology 2003",
    text:
      "Wilkinson CP, Ferris FL 3rd, Klein RE, et al. Proposed international clinical diabetic " +
      "retinopathy and diabetic macular edema disease severity scales. Ophthalmology. " +
      "2003;110(9):1677–1682.",
    links: [
      {
        label: "doi:10.1016/S0161-6420(03)00475-5",
        href: "https://doi.org/10.1016/S0161-6420(03)00475-5",
      },
    ],
  },
  {
    id: "benchmark",
    role: "Benchmark the training followed",
    short: "Isztl et al., PLoS One 2026",
    text:
      "Isztl D, Spitznagel T, Somfai GM, Santos R. Compact vision models match domain-specific " +
      "foundation models for several retinal imaging classification tasks: A systematic benchmark. " +
      "PLoS One. 2026;21(8):e0356202.",
    links: [
      {
        label: "doi:10.1371/journal.pone.0356202",
        href: "https://doi.org/10.1371/journal.pone.0356202",
      },
    ],
  },
];
