# Original conveyor prototype

The 2022 thesis and the 2021 paper describe a laboratory grader, not only a classifier. A fruit was photographed on a rotating slab, graded in MATLAB on a PC, and then dropped onto a short belt that carried it past a gate. This repository reimplements the vision pipeline. It does not flash an Arduino or a PIC, and it does not claim to operate that machine.

The photographs and drawings below are the author’s thesis plates and the figures of Sean, Y. D., Smith, D. D., Bitra, V. S. P., Bera, V., & Umar, S. N. (2021), *Current Journal of Applied Science and Technology, 40*(36), 1–11, DOI [10.9734/cjast/2021/v40i3631576](https://doi.org/10.9734/cjast/2021/v40i3631576). They are included so the hardware can be read with the software. They are not covered by the MIT licence on the Python code.

The work was done at Dr. NTR College of Agricultural Engineering, Bapatla, Acharya N.G. Ranga Agricultural University. Fruits were bought at the Vijayawada market (the paper also says “local fields” and “local market yard (mandis)”).

## Signal path

```mermaid
flowchart LR
    cam[USB camera] --> matlab[MATLAB on the PC]
    matlab --> uno[Arduino Uno ATmega328]
    uno --> pic[PIC16F877A]
    pic --> lcd[LCD]
    pic --> relays[Relay board]
    relays --> motors[Five 12 V gear motors]
```

The paper’s block diagram (Figure 1) draws the same chain: USB camera, MATLAB / PC, Arduino, PIC, then relay units to two motors for rotate and tilt, two motors for the belt pulleys, and one motor for the gate.

![Paper Figures 1 and 2: block diagram and the Quantum webcam](../docs/figures/10_paper_p4_hardware_block_diagram_and_camera.png)

*Sean et al. 2021, page 4, Figures 1 and 2. The camera in the figure is the Quantum QHM495LM.*

## Camera

Chapter III and the paper specify a Quantum QHM495LM USB webcam:

- USB 2.0, CMOS, automatic or manual exposure, automatic white balance, anti-flicker 50 or 60 Hz
- Lens quoted as f = 6.0, F = 2.0, focus from 4 cm to infinity
- Frame rate “30 fps (MAX)”
- Six white LEDs for working in the dark

Two resolutions are written down and they do not match: the camera is called “25 megapixels” in Table 3.2 and Chapter V, and “medium resolution 1200×1600 RGB” in §3.6.2.1.3. Both are quoted. The paper alone says captured frames were cropped to 680×420. The Python pipeline does not use either size. It resizes to 256×256, which is the FruitNet processed size.

Placement in §3.3.2.6: “The camera was placed at a height of 38 cm and 24 cm from circular slab.”

## Slab, belt, motors

The fruit sat on a circular slab. The thesis describes it as 10 cm in diameter and 4 cm high, turned by a 10 RPM gear motor. It stepped **36° ten times** for a full turn. The camera wrote **ten JPEG frames** per fruit, with about a one-second pause. After the decision, the slab tilted and the fruit fell onto the belt.

The belt is a 1 m, 3-ply nylon conveyor. The paper gives the width as 0.12 m and, on the next page, as 4.5 inches. It was meant to carry a fruit of about 250 g. Five 12 V gear motors: two for slab rotate and tilt, two for the pulleys, one for the open/close gate.

![Thesis Plate 4.1, conveyor on the bench](../docs/figures/01_plate4-1_conveyor_setup.jpg)

*Thesis Plate 4.1. The bench prototype: belt housing, camera on a slotted upright, and the controller boards in front.*

![Thesis Plate 4.2, top view](../docs/figures/02_plate4-2_conveyor_top.jpg)

*Thesis Plate 4.2. Top of the bench: nylon belt, white rotating slab, LCD and relay boards, and the power strip.*

![Chapter III Figure 3.2, line diagram](../docs/figures/03_fig3-2_cad_line_diagram.png)

*Chapter III Figure 3.2. Line diagram of the rig: slab, camera post, belt, and the electronics tray.*

![Chapter III Figure 3.3, first view](../docs/figures/04_fig3-3a_conveyor_view.png)

*Chapter III Figure 3.3a. Rendered isometric view: belt housing, camera post, magenta slab, and the supply on the base.*

![Chapter III Figure 3.3, second view](../docs/figures/05_fig3-3b_conveyor_view.png)

*Chapter III Figure 3.3b. Side elevation of the same model, with the camera above the slab and the transformer on the base.*

![Paper Figures 3 and 4: full setup and the rotating slab](../docs/figures/11_paper_p5_conveyor_and_rotating_slab.png)

*Sean et al. 2021, page 5, Figures 3 and 4. Figure 4 shows a lime on the circular slab, with the tilt and rotate motors beside it.*

## Arduino Uno and PIC16F877A

The PC sent a serial character to an Arduino Uno (ATmega328). The Uno sat between the PC and the relay board because the PIC did not have a convenient USB port. The paper’s page 6 lists the rest of the actuating parts: PIC16F877A, relay units, LCD, potentiometer, transformer, bridge rectifier, electrolytic capacitors, and a regulator. The Uno itself is described there as the ATmega328 board with 14 digital pins, 6 of them PWM, 6 analog inputs, a 16 MHz resonator, and an ATmega16U2 USB-serial converter rather than an FTDI chip.

The PIC listing in the appendix is a step list rather than a full C file. It configures ports, reads two ADC channels, and displays **GOOD** or **BAD** on the LCD. Above a threshold of 1005 on one channel it runs the pulley motors anti-clockwise for a good fruit; the other channel does the same for a bad fruit.

The Arduino listing (appendix section A.I) is pasted C. It listens at 9600 baud and reacts to single characters:

| Character | What the listing does |
|---|---|
| `r` | Pulse pin 9 (commented “Rotate Fruit”), then call `inita()` |
| `p` | Drive pin 2 high and pin 3 low for 1 s |
| `q` | Drive pin 3 high and pin 2 low for 1 s |
| `s` | Stop, then raise pin 10 |

Analog input 0 above 800 drives pin 8 high (“Door open”). Analog input 5 above 1010 drives pin 8 low (“Door close”). The LCD is constructed on pins 12, 11, 2, 3, 4, 5, while `setup` and `loop` also use pins 2 and 3 as motor outputs. That overlap is in the listing as transcribed. It is not corrected here.

The full transcription, including the MATLAB camera capture and the image-processing fragments, is in [`original_matlab/`](../original_matlab/README.md).

![Paper Figures 5 and 6: circuit and database capture](../docs/figures/12_paper_p6_circuit_and_database_creation.png)

*Sean et al. 2021, page 6. Figure 5 is the circuit: laptop to Arduino Uno, and the PIC driving three motor channels through relays. Figure 6 shows database capture, with the MATLAB session on the laptop beside the rig.*

## What one fruit took

The paper’s Table 2 (page 8) adds the motion, not the vision time: rotation 42 s, tilting 3 s, open/close 5 s, **50 s per fruit**. The abstract repeats 50 seconds per fruit. Ten views at one second plus the mechanical moves are in that budget. The Python demo grades a single uploaded frame. It does not spend 50 seconds, and it does not take ten views.

## Vision steps on that machine

Chapter III Figure 3.34 is the software chain the conveyor was built around: acquisition, preprocessing, segmentation, feature extraction, classification.

![Chapter III Figure 3.34](../docs/figures/06_fig3-34_image_processing_flowchart.png)

*Chapter III Figure 3.34. Image acquisition → pre-processing → segmentation → feature extraction → classification.*

The file kept with the wavelet figure is a photograph of the MATLAB editor, not a sub-band diagram. It shows the appendix fragment: a 3×3 median on each channel, then a fixed grayscale threshold (`rgb2gray(a)<160`) and `imfill`. The chapter text specifies Otsu. Both are discussed in [`docs/method_mapping.md`](../docs/method_mapping.md).

![Appendix image-processing fragment, as embedded in the thesis](../docs/figures/07_fig3-42_dwt_decomposition.png)

*Embedded editor view associated with Chapter III Figure 3.42. Median filter, then a fixed threshold. The `dwt2` / `wavedec2` calls continue below the crop.*
