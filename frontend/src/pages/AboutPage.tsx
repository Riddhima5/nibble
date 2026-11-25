import type { ReactNode } from "react";
import { LogoMark } from "../components/Logo";

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="card space-y-3">
      <h2 className="text-2xl font-bold">{title}</h2>
      {children}
    </section>
  );
}

const box = "fill-saffron-100 stroke-saffron-600 dark:fill-saffron-950 dark:stroke-saffron-400";
const box2 = "fill-sky-100 stroke-sky-600 dark:fill-sky-950 dark:stroke-sky-400";
const ink = "fill-stone-800 dark:fill-stone-100";
const line = "stroke-stone-500 dark:stroke-stone-400";

/** U shape: encoder blocks go down, decoder blocks come back up, skips across. */
function UNetDiagram({ attention = false }: { attention?: boolean }) {
  const enc = [
    [20, 10],
    [45, 40],
    [70, 70],
  ];
  const dec = [
    [250, 10],
    [225, 40],
    [200, 70],
  ];
  return (
    <svg
      viewBox="0 0 320 130"
      className="h-auto w-full max-w-sm"
      role="img"
      aria-label={
        attention
          ? "Attention U-Net: encoder, decoder, and attention gates on the skip connections"
          : "U-Net: encoder down, decoder up, skip connections across"
      }
    >
      {enc.map(([x, y], i) => (
        <g key={`s${i}`}>
          <line
            x1={x + 50}
            y1={y + 10}
            x2={dec[i][0]}
            y2={dec[i][1] + 10}
            className={line}
            strokeDasharray="4 3"
          />
          {attention && (
            <g>
              <circle
                cx={(x + 50 + dec[i][0]) / 2}
                cy={y + 10}
                r="8"
                className={box2}
                strokeWidth="1.5"
              />
              <text
                x={(x + 50 + dec[i][0]) / 2}
                y={y + 14}
                textAnchor="middle"
                fontSize="10"
                className={ink}
              >
                α
              </text>
            </g>
          )}
        </g>
      ))}
      {enc.map(([x, y], i) => (
        <rect
          key={`e${i}`}
          x={x}
          y={y}
          width="50"
          height="20"
          rx="5"
          className={box}
          strokeWidth="1.5"
        />
      ))}
      {dec.map(([x, y], i) => (
        <rect
          key={`d${i}`}
          x={x}
          y={y}
          width="50"
          height="20"
          rx="5"
          className={box}
          strokeWidth="1.5"
        />
      ))}
      <rect x="125" y="100" width="70" height="22" rx="5" className={box2} strokeWidth="1.5" />
      <text x="160" y="115" textAnchor="middle" fontSize="10" className={ink}>
        bottleneck
      </text>
      <text x="45" y="125" textAnchor="middle" fontSize="10" className={ink}>
        encoder
      </text>
      <text x="275" y="125" textAnchor="middle" fontSize="10" className={ink}>
        decoder
      </text>
    </svg>
  );
}

function DeepLabDiagram() {
  const rates = ["1×1", "r=6", "r=12", "r=18", "pool"];
  return (
    <svg
      viewBox="0 0 320 130"
      className="h-auto w-full max-w-sm"
      role="img"
      aria-label="DeepLabV3+: backbone, atrous spatial pyramid pooling with several dilation rates, and a light decoder"
    >
      <rect x="5" y="45" width="60" height="40" rx="6" className={box} strokeWidth="1.5" />
      <text x="35" y="69" textAnchor="middle" fontSize="10" className={ink}>
        backbone
      </text>
      {rates.map((r, i) => (
        <g key={r}>
          <line x1="65" y1="65" x2="100" y2={12 + i * 24} className={line} />
          <rect
            x="100"
            y={3 + i * 24}
            width="50"
            height="18"
            rx="4"
            className={box2}
            strokeWidth="1.5"
          />
          <text x="125" y={15 + i * 24} textAnchor="middle" fontSize="9" className={ink}>
            {r}
          </text>
          <line x1="150" y1={12 + i * 24} x2="185" y2="65" className={line} />
        </g>
      ))}
      <rect x="185" y="50" width="45" height="30" rx="5" className={box} strokeWidth="1.5" />
      <text x="207" y="69" textAnchor="middle" fontSize="10" className={ink}>
        ASPP
      </text>
      <line x1="230" y1="65" x2="250" y2="65" className={line} />
      <rect x="250" y="50" width="62" height="30" rx="5" className={box} strokeWidth="1.5" />
      <text x="281" y="69" textAnchor="middle" fontSize="10" className={ink}>
        decoder
      </text>
      <path
        d="M35 85 Q 35 120 281 120 L 281 80"
        fill="none"
        className={line}
        strokeDasharray="4 3"
      />
      <text x="160" y="116" textAnchor="middle" fontSize="9" className={ink}>
        low-level features
      </text>
    </svg>
  );
}

const MODELS = [
  {
    name: "U-Net (baseline)",
    text: "The classic encoder–decoder. The encoder shrinks the image into features, the decoder grows them back to a full-size mask, and skip connections carry fine detail across. We train it from scratch as the baseline.",
    diagram: <UNetDiagram />,
  },
  {
    name: "Attention U-Net",
    text: "Same U shape, but with an ImageNet-pretrained encoder (ResNet34 by default) and attention gates (α) on each skip connection. The gates learn to pass through food regions and suppress plate, table and clutter.",
    diagram: <UNetDiagram attention />,
  },
  {
    name: "DeepLabV3+",
    text: "Uses atrous (dilated) convolutions at several rates in parallel (ASPP) to see small and large food items at once, then a light decoder that mixes in low-level features for sharp boundaries.",
    diagram: <DeepLabDiagram />,
  },
];

export function AboutPage() {
  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <header className="flex flex-col items-center gap-2 text-center">
        <LogoMark size={56} />
        <h1 className="text-4xl font-bold tracking-tight">About Nibble</h1>
        <p className="muted max-w-2xl">
          Nibble segments the food in a photo pixel by pixel, works out roughly how much of each
          food is on the plate, and turns that into a calorie estimate. It also compares three
          segmentation architectures side by side.
        </p>
      </header>

      <Section title="The models">
        <div className="space-y-6">
          {MODELS.map((m) => (
            <div key={m.name} className="grid items-center gap-4 sm:grid-cols-[1fr_1.1fr]">
              <div>
                <h3 className="text-lg font-semibold">{m.name}</h3>
                <p className="muted mt-1">{m.text}</p>
              </div>
              <div className="flex justify-center">{m.diagram}</div>
            </div>
          ))}
        </div>
      </Section>

      <Section title="Datasets">
        <ul className="list-disc space-y-2 pl-5">
          <li>
            <strong>FoodSeg103</strong> — about 7,000 images with pixel-level masks for 103
            ingredient classes plus background. This is the main segmentation dataset, and Nibble's
            class list and colours follow it.
          </li>
          <li>
            <strong>UECFOOD-256</strong> — 256 dishes (including many Asian dishes) with bounding
            boxes, used for extra food variety.
          </li>
          <li>
            <strong>Food-101</strong> — 101,000 images in 101 dish categories, used for
            classification and encoder pretraining.
          </li>
        </ul>
      </Section>

      <Section title="How calories are estimated">
        <ol className="list-decimal space-y-2 pl-5">
          <li>
            <strong>Scale.</strong> We look for the plate (a circle or an ellipse) and assume it is
            26 cm across (you can change this). That gives pixels per centimetre. With no plate, we
            assume the photo spans about 35 cm.
          </li>
          <li>
            <strong>Area.</strong> Pixels of each food ÷ (pixels per cm)² = area in cm².
          </li>
          <li>
            <strong>Weight.</strong> Area × typical thickness × typical density for that kind of
            food (rice, curry, bread, fruit…).
          </li>
          <li>
            <strong>Calories.</strong> Grams × kcal per 100 g ÷ 100, using approximate USDA-style
            averages for all 103 FoodSeg103 classes.
          </li>
        </ol>
        <p className="muted text-sm">
          Every assumption behind a result is listed under "How we estimated this".
        </p>
      </Section>

      <Section title="Limitations">
        <ul className="list-disc space-y-2 pl-5">
          <li>
            <strong>Limited Indian food coverage.</strong> FoodSeg103 covers mostly Western and East
            Asian dishes, so curries, dals, rotis and other Indian dishes are often mislabelled.
          </li>
          <li>
            <strong>Short training.</strong> U-Net and Attention U-Net were trained for 10–15 epochs
            at 256px on a free GPU; DeepLabV3+ was retrained for 40 epochs at 512px (test mIoU
            29.9%). All are well below published FoodSeg103 results. Items the model is less than
            30% sure about are marked "uncertain" and left out of the total, and you can correct any
            label.
          </li>
          <li>
            A single 2D photo can't see depth. Thickness is a per-food guess, so heaped or stacked
            food is under-counted.
          </li>
          <li>
            Oil, ghee, butter, sugar and dressings are mostly invisible but add a lot of calories.
          </li>
          <li>
            FoodSeg103 labels ingredients, not dishes. A dal or a curry is counted as "soup" or
            "sauce", and a roti as "bread".
          </li>
          <li>Plate size varies (thalis are often 30 cm or more), and that changes the scale.</li>
          <li>
            In demo mode (no trained weights), foods are guessed from colour clusters, so the
            results only illustrate how the app works.
          </li>
          <li>Nibble is a student project, not medical or dietary advice.</li>
        </ul>
      </Section>

      <p className="muted pb-4 text-center text-sm">
        Built for <strong>CSET 455 Agile Software Development Lab, Bennett University</strong>.
      </p>
    </div>
  );
}
