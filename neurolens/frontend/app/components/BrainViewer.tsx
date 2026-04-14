"use client";

import { useRef, useEffect, useState, Suspense, useCallback } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { OBJLoader } from "three-stdlib";

/* ── Brain Region Definitions in FreeSurfer RAS coordinates ────────────
 * Each region has a 3D center in mm (FreeSurfer pial space) + radius.
 * LH: x ∈ [-70, 3]  RH: x ∈ [-3, 69]  Y: posterior(-100) → anterior(70)
 * Z: inferior(-50) → superior(80)
 * Coordinates are approximate MNI/Talairach equivalents.
 * ──────────────────────────────────────────────────────────────────── */

interface RegionDef {
  name: string;
  lh: [number, number, number] | null;
  rh: [number, number, number] | null;
  radius: number;
}

const BRAIN_REGIONS: RegionDef[] = [
  { name: "V1 (Primary Visual)",       lh: [-10, -90,  4], rh: [10, -90,  4], radius: 18 },
  { name: "V2/V3 (Extrastriate)",      lh: [-18, -85, 10], rh: [18, -85, 10], radius: 20 },
  { name: "MT/V5 (Motion Area)",       lh: [-44, -70,  0], rh: [44, -70,  0], radius: 15 },
  { name: "Fusiform Face Area",        lh: [-40, -55,-18], rh: [40, -55,-18], radius: 14 },
  { name: "A1 (Primary Auditory)",     lh: [-48, -22,  8], rh: [48, -22,  8], radius: 14 },
  { name: "Superior Temporal Gyrus",   lh: [-55, -15, -2], rh: [55, -15, -2], radius: 18 },
  { name: "Broca's Area (IFG)",        lh: [-48,  20,  8], rh: null,          radius: 16 },
  { name: "Wernicke's Area (pSTG)",    lh: [-55, -40, 15], rh: null,          radius: 16 },
  { name: "Angular Gyrus",             lh: [-45, -65, 30], rh: null,          radius: 16 },
  { name: "DLPFC (Dorsolateral Prefrontal)", lh: [-40, 35, 30], rh: [40, 35, 30], radius: 18 },
  { name: "Intraparietal Sulcus",      lh: [-30, -55, 45], rh: [30, -55, 45], radius: 16 },
  { name: "Frontal Eye Fields",        lh: [-30,  -2, 50], rh: [30,  -2, 50], radius: 14 },
  { name: "TPJ (Temporoparietal Junction)", lh: null, rh: [55, -50, 22], radius: 16 },
  { name: "Anterior Insula",           lh: [-35,  15,  0], rh: [35,  15,  0], radius: 14 },
  { name: "mPFC (Medial Prefrontal)",  lh: [ -5,  50, 15], rh: [ 5,  50, 15], radius: 18 },
  { name: "PCC/Precuneus",             lh: [ -5, -55, 30], rh: [ 5, -55, 30], radius: 18 },
  { name: "Temporal Pole",             lh: [-40,  15,-30], rh: [40,  15,-30], radius: 14 },
  { name: "OFC (Orbitofrontal)",       lh: [-25,  35,-15], rh: [25,  35,-15], radius: 16 },
  { name: "Temporal Fusiform Cortex",  lh: [-35, -40,-20], rh: [35, -40,-20], radius: 14 },
  { name: "M1 (Primary Motor)",        lh: [-35, -15, 55], rh: [35, -15, 55], radius: 16 },
  { name: "S1 (Primary Somatosensory)",lh: [-35, -30, 55], rh: [35, -30, 55], radius: 16 },
  { name: "SMA (Supplementary Motor)", lh: [ -5,  -5, 60], rh: [ 5,  -5, 60], radius: 14 },
];

/* ── Activation color map ──────────────────────────────────────────────── */

function activationToColor(value: number): [number, number, number] {
  const v = Math.max(0, Math.min(1, value));
  if (v < 0.15) {
    const t = v / 0.15;
    return [0.25 + t * 0.1, 0.25 + t * 0.1, 0.28 + t * 0.05];
  } else if (v < 0.4) {
    const t = (v - 0.15) / 0.25;
    return [0.35 - t * 0.15, 0.35 + t * 0.2, 0.33 + t * 0.35];
  } else if (v < 0.65) {
    const t = (v - 0.4) / 0.25;
    return [0.2 + t * 0.8, 0.55 + t * 0.35, 0.68 - t * 0.5];
  } else if (v < 0.85) {
    const t = (v - 0.65) / 0.2;
    return [1.0, 0.9 - t * 0.4, 0.18 - t * 0.1];
  } else {
    const t = (v - 0.85) / 0.15;
    return [1.0, 0.5 - t * 0.35, 0.08 + t * 0.02];
  }
}

/* ── Pre-compute per-vertex region influence (done ONCE per mesh) ──────
 * For each vertex, store which regions influence it and with what weight.
 * This avoids recomputing 144K × 22 exp() calls on every activation update.
 * ──────────────────────────────────────────────────────────────────────── */

interface VertexInfluence {
  regionIdx: number;
  weight: number;
}

function precomputeInfluenceMap(
  positions: THREE.BufferAttribute,
  side: "left" | "right"
): VertexInfluence[][] {
  const n = positions.count;
  const influenceMap: VertexInfluence[][] = new Array(n);

  // Collect regions applicable to this hemisphere
  const regionData: { cx: number; cy: number; cz: number; r2: number; idx: number }[] = [];
  for (let i = 0; i < BRAIN_REGIONS.length; i++) {
    const region = BRAIN_REGIONS[i];
    const center = side === "left" ? region.lh : region.rh;
    if (!center) continue;
    regionData.push({
      cx: center[0], cy: center[1], cz: center[2],
      r2: region.radius * region.radius,
      idx: i,
    });
  }

  for (let v = 0; v < n; v++) {
    const vx = positions.getX(v);
    const vy = positions.getY(v);
    const vz = positions.getZ(v);
    const influences: VertexInfluence[] = [];

    for (const rd of regionData) {
      const dx = vx - rd.cx;
      const dy = vy - rd.cy;
      const dz = vz - rd.cz;
      const dist2 = dx * dx + dy * dy + dz * dz;
      const w = Math.exp(-dist2 / (2 * rd.r2));
      if (w > 0.01) {
        influences.push({ regionIdx: rd.idx, weight: w });
      }
    }

    influenceMap[v] = influences;
  }

  return influenceMap;
}

/* ── Apply activations using precomputed influence map (fast) ──────────── */

function applyActivations(
  influenceMap: VertexInfluence[][],
  regionActivations: Record<string, number>
): Float32Array {
  const n = influenceMap.length;
  const colors = new Float32Array(n * 3);

  // Build region index → activation value lookup
  const regionValues: number[] = BRAIN_REGIONS.map(
    (r) => regionActivations[r.name] ?? 0
  );

  // Check if we have any real activations
  const hasData = Object.keys(regionActivations).length > 0;
  if (!hasData) {
    for (let v = 0; v < n; v++) {
      colors[v * 3] = 0.28;
      colors[v * 3 + 1] = 0.28;
      colors[v * 3 + 2] = 0.3;
    }
    return colors;
  }

  for (let v = 0; v < n; v++) {
    const influences = influenceMap[v];
    let totalWeight = 0;
    let weightedActivation = 0;

    for (let i = 0; i < influences.length; i++) {
      const inf = influences[i];
      const actVal = regionValues[inf.regionIdx];
      weightedActivation += inf.weight * actVal;
      totalWeight += inf.weight;
    }

    const act = totalWeight > 0 ? weightedActivation / totalWeight : 0;
    const [r, g, b] = activationToColor(act);
    colors[v * 3] = r;
    colors[v * 3 + 1] = g;
    colors[v * 3 + 2] = b;
  }

  return colors;
}

/* ── Hemisphere mesh component using real OBJ ──────────────────────────── */

interface HemiMeshProps {
  side: "left" | "right";
  regionActivations: Record<string, number>;
}

function HemiMesh({ side, regionActivations }: HemiMeshProps) {
  const meshRef = useRef<THREE.Mesh>(null);
  const [geometry, setGeometry] = useState<THREE.BufferGeometry | null>(null);
  const influenceMapRef = useRef<VertexInfluence[][] | null>(null);

  // Load OBJ manually to avoid useLoader Suspense issues
  useEffect(() => {
    const loader = new OBJLoader();
    const url = side === "left" ? "/brain_lh.obj" : "/brain_rh.obj";
    loader.load(
      url,
      (obj) => {
        obj.traverse((child) => {
          if (child instanceof THREE.Mesh && !geometry) {
            const geom = child.geometry.clone();
            geom.computeVertexNormals();

            // Pre-compute influence map (slow, but only once)
            const positions = geom.getAttribute("position") as THREE.BufferAttribute;
            influenceMapRef.current = precomputeInfluenceMap(positions, side);

            // Apply initial baseline color
            const n = positions.count;
            const baseColors = new Float32Array(n * 3);
            for (let i = 0; i < n; i++) {
              baseColors[i * 3] = 0.28;
              baseColors[i * 3 + 1] = 0.28;
              baseColors[i * 3 + 2] = 0.3;
            }
            geom.setAttribute("color", new THREE.BufferAttribute(baseColors, 3));

            setGeometry(geom);
          }
        });
      },
      undefined,
      (err) => {
        console.error(`Failed to load ${side} hemisphere:`, err);
      }
    );
  }, [side]); // eslint-disable-line react-hooks/exhaustive-deps

  // Apply activation colors whenever regionActivations change
  useEffect(() => {
    if (!geometry || !influenceMapRef.current) return;

    const colors = applyActivations(influenceMapRef.current, regionActivations);
    geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geometry.attributes.color.needsUpdate = true;
  }, [regionActivations, geometry]);

  if (!geometry) return null;

  return (
    <mesh ref={meshRef} geometry={geometry}>
      <meshPhongMaterial vertexColors shininess={25} specular={0x222222} />
    </mesh>
  );
}

/* ── Auto-rotation ─────────────────────────────────────────────────────── */

function AutoRotate({ enabled }: { enabled: boolean }) {
  const controlsRef = useRef<any>(null); // eslint-disable-line @typescript-eslint/no-explicit-any
  useFrame(() => {
    if (controlsRef.current && enabled) {
      controlsRef.current.autoRotate = true;
      controlsRef.current.autoRotateSpeed = 1.2;
      controlsRef.current.update();
    }
  });
  return (
    <OrbitControls
      ref={controlsRef}
      enablePan={false}
      minDistance={100}
      maxDistance={400}
      autoRotate={enabled}
      autoRotateSpeed={1.2}
    />
  );
}

/* ── Main exported component ───────────────────────────────────────────── */

interface BrainViewerProps {
  regionActivations: Record<string, number>;
  autoRotate?: boolean;
}

export default function BrainViewer({
  regionActivations,
  autoRotate = true,
}: BrainViewerProps) {
  return (
    <div className="w-full h-full rounded-xl overflow-hidden bg-[#0d0d1a]">
      <Canvas
        camera={{ position: [0, 30, 220], fov: 40, near: 1, far: 800 }}
        gl={{ antialias: true }}
      >
        <ambientLight intensity={0.55} />
        <directionalLight position={[80, 100, 120]} intensity={0.85} />
        <directionalLight position={[-60, -40, -80]} intensity={0.25} />
        <directionalLight position={[0, 120, 0]} intensity={0.3} />
        <group rotation={[-Math.PI / 2, 0, 0]} scale={0.7}>
          <group position={[-20, 0, 0]}>
            <HemiMesh side="left" regionActivations={regionActivations} />
          </group>
          <group position={[20, 0, 0]}>
            <HemiMesh side="right" regionActivations={regionActivations} />
          </group>
        </group>
        <AutoRotate enabled={autoRotate} />
      </Canvas>
    </div>
  );
}
