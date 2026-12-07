/**
 * AgroVision AI — Interactive 3D WebGL Botanical Canopy & Neural Core
 * Renders an interactive Three.js 3D wireframe botanical core, orbital rings,
 * and floating spore particle cloud inside #hero3dCanvas, reacting smoothly
 * to cursor movement and scroll depth (with prefers-reduced-motion support).
 */
document.addEventListener("DOMContentLoaded", () => {
    const canvas = document.getElementById("hero3dCanvas");
    if (!canvas || typeof window.THREE === "undefined") return;
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

    const THREE = window.THREE;
    const container = canvas.parentElement;
    if (!container) return;

    let renderer;
    try {
        renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true, powerPreference: "high-performance" });
    } catch (_err) {
        return; // Graceful fallback if WebGL context unavailable
    }

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(
        48,
        Math.max(1, container.clientWidth) / Math.max(1, container.clientHeight),
        0.1,
        100
    );
    camera.position.set(0, 0, 7.2);

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(container.clientWidth, container.clientHeight, false);

    // Master 3D Group shifted slightly right on desktop to frame the scanner card
    const rig = new THREE.Group();
    rig.position.set(window.innerWidth >= 992 ? 2.1 : 0, 0, 0);
    scene.add(rig);

    // Inner Glowing Geodesic Bio-Core
    const coreGeo = new THREE.IcosahedronGeometry(1.75, 1);
    const coreMat = new THREE.MeshBasicMaterial({
        color: 0x34d399,
        wireframe: true,
        transparent: true,
        opacity: 0.22,
    });
    const coreMesh = new THREE.Mesh(coreGeo, coreMat);
    rig.add(coreMesh);

    // Inner Octahedron Gold Accent Lattice
    const innerGeo = new THREE.OctahedronGeometry(1.05, 0);
    const innerMat = new THREE.MeshBasicMaterial({
        color: 0xfbbf24,
        wireframe: true,
        transparent: true,
        opacity: 0.28,
    });
    const innerMesh = new THREE.Mesh(innerGeo, innerMat);
    rig.add(innerMesh);

    // Dual Orbital Rings
    const ringGeo1 = new THREE.TorusGeometry(2.35, 0.015, 12, 96);
    const ringMat1 = new THREE.MeshBasicMaterial({
        color: 0x6ee7b7,
        transparent: true,
        opacity: 0.34,
    });
    const ring1 = new THREE.Mesh(ringGeo1, ringMat1);
    ring1.rotation.x = Math.PI / 2.6;
    ring1.rotation.y = 0.35;
    rig.add(ring1);

    const ringGeo2 = new THREE.TorusGeometry(2.85, 0.012, 12, 110);
    const ringMat2 = new THREE.MeshBasicMaterial({
        color: 0xfcd34d,
        transparent: true,
        opacity: 0.2,
    });
    const ring2 = new THREE.Mesh(ringGeo2, ringMat2);
    ring2.rotation.x = -Math.PI / 3.1;
    ring2.rotation.z = 0.55;
    rig.add(ring2);

    // Botanical Spore & Pollen Particle Field
    const particleCount = 180;
    const positions = new Float32Array(particleCount * 3);
    const colors = new Float32Array(particleCount * 3);
    const emerald = new THREE.Color(0x6ee7b7);
    const gold = new THREE.Color(0xfcd34d);

    for (let i = 0; i < particleCount; i++) {
        const radius = 1.6 + Math.random() * 4.5;
        const theta = Math.random() * Math.PI * 2;
        const phi = Math.acos(2 * Math.random() - 1);
        positions[i * 3] = radius * Math.sin(phi) * Math.cos(theta);
        positions[i * 3 + 1] = radius * Math.sin(phi) * Math.sin(theta) * 0.72;
        positions[i * 3 + 2] = radius * Math.cos(phi);

        const c = i % 5 === 0 ? gold : emerald;
        colors[i * 3] = c.r;
        colors[i * 3 + 1] = c.g;
        colors[i * 3 + 2] = c.b;
    }

    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    pGeo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    const pMat = new THREE.PointsMaterial({
        size: 0.055,
        vertexColors: true,
        transparent: true,
        opacity: 0.72,
    });
    const particles = new THREE.Points(pGeo, pMat);
    rig.add(particles);

    let targetX = 0;
    let targetY = 0;
    let scrollFactor = 0;

    container.addEventListener(
        "mousemove",
        (e) => {
            const rect = container.getBoundingClientRect();
            targetX = ((e.clientX - rect.left) / rect.width - 0.5) * 0.8;
            targetY = ((e.clientY - rect.top) / rect.height - 0.5) * 0.6;
        },
        { passive: true }
    );

    window.addEventListener(
        "scroll",
        () => {
            scrollFactor = Math.min(1, window.scrollY / 600);
        },
        { passive: true }
    );

    const onResize = () => {
        const w = Math.max(1, container.clientWidth);
        const h = Math.max(1, container.clientHeight);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h, false);
        rig.position.x = window.innerWidth >= 992 ? 2.1 : 0;
    };
    window.addEventListener("resize", onResize, { passive: true });

    let rafId = 0;
    const clock = new THREE.Clock();

    const animate = () => {
        rafId = requestAnimationFrame(animate);
        const t = clock.getElapsedTime();

        coreMesh.rotation.y = t * 0.22;
        coreMesh.rotation.x = Math.sin(t * 0.35) * 0.18;
        innerMesh.rotation.y = -t * 0.35;
        innerMesh.rotation.z = t * 0.24;
        ring1.rotation.z = t * 0.16;
        ring2.rotation.y = -t * 0.14;
        particles.rotation.y = t * 0.05;

        // Smooth camera & rig reaction to mouse + scroll depth
        rig.rotation.y += (targetX * 0.6 - rig.rotation.y) * 0.04;
        rig.rotation.x += (-targetY * 0.5 + scrollFactor * 0.35 - rig.rotation.x) * 0.04;
        rig.position.y = Math.sin(t * 0.9) * 0.08 - scrollFactor * 0.65;

        renderer.render(scene, camera);
    };

    document.addEventListener("visibilitychange", () => {
        if (document.hidden && rafId) {
            cancelAnimationFrame(rafId);
            rafId = 0;
        } else if (!document.hidden && !rafId) {
            clock.getDelta();
            animate();
        }
    });

    animate();
});
