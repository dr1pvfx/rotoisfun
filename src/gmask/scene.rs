//! Flame scene scaffolding. Node numbers double as lookup-table paths.
//! The hidden scene owns cameras 1..=3 and one Axis/GMask pair per contour.
use super::{Sample, channel, scalar};
use crate::model::Project;
use anyhow::Result;
use std::io::Write;

pub(super) fn begin(w: &mut impl Write, p: &Project, date: &str, count: usize) -> Result<()> {
    let (width, height, first) = (p.width, p.height, p.first);
    let aspect = width as f64 / height as f64;
    let frames = p.last - p.first + 1;
    writeln!(
        w,
        "Module Mask
Program Flame
Version 2025.2.1
FileVersion 4.000000
CreationDate {date}

FrameWidth {width}
FrameHeight {height}
FramePixelFormat 124
FrameAspectRatio {aspect:.9}
FrameDominance 2
FrameColourSpace \"Unknown\"

\tMinFrame {first}
\tCurrentFrame {first}
\tMaxFrames {frames}
\tAnimRefFrame {first}
\tShadingMode no
\tWireframeMode no
\tZBufferMode yes
\tFilteringDefault Linear
\tPremultipliedDefault no
\tUntitledOutputs no
\tAppendTypeOutputs yes
\tLinetestMode no
\tDefaultHideCams no
\tHideCams no
\tCurrentCamera 30
\tGridMode 3
\tGrid3DColour 0.3 0.3 0.3
\tCameraPlaneType 0
\tPlayLockMode no
\tQuickResolution 6
\tAntiAliasingLevel 0
\tAntiAliasingSoftness 1
\tMotionBlurEditor"
    )?;
    let weights = [50, 100, 150].map(|frame| Sample {
        frame,
        value: 1.,
        hold: false,
    });
    channel(w, "", 1., &weights)?;
    writeln!(
        w,
        "\t\tChannelEnd\n\tTopLevelChannel\n\t\tChannel rotoisfun\n\t\t\tUncollapsed\n\t\t\tEnd"
    )?;
    for (group, name, default) in [
        ("ResultCamChannel", "ResultCamera", 0.),
        ("MotionBlurTopChannel", "motion_blur", 0.),
        ("MotionBlurPhaseChannel", "phase", 0.),
        ("SoftwareAA", "SoftwareAA", 0.),
        ("MotionBlurEnableChannel", "enable", 0.),
        ("MotionBlurShutterChannel", "shutter", 0.5),
        ("MotionBlurSamplesChannel", "samples", 8.),
        ("SoftwareAASamples", "samples_n", 128.),
    ] {
        writeln!(w, "\t{group}")?;
        if matches!(group, "MotionBlurTopChannel" | "SoftwareAA") {
            writeln!(w, "\t\tChannel {name}\n\t\t\tUncollapsed\n\t\t\tEnd")?;
        } else {
            scalar(w, name, default)?;
            writeln!(w, "\t\tChannelEnd")?;
        }
    }
    writeln!(
        w,
        "\t\tDofMode no
\t\tDofSoftness 1
\t\tFogMode Off
\t\tFogColour 0 0 0
\t\tFogStart 0
\t\tFogEnd 1
\t\tFogRange 1
\t\tProjectorMotionPathMode no
\t\tCamMotionPathMode no
\t\tAxisMotionPathMode no
\t\tLightMotionPathMode no
\t\tPropScalingMode yes
\t\tSPropScalingMode yes
\t\tYSnapMode no
\t\tYGridSize 1
\t\tUpdateMode yes
\t\tInteractiveMode 14680064
\t\tAutoParentMode yes
\t\tForceProxyUpdate yes
\t\tSnapTo3DMode no
\t\tSnapToZMode yes
\t\tDrawIconsMode IconsOn
\t\tDrawSelectionMode Outline
\t\tWidgetOcclusion no
\t\tIconTransparency 0
\t\tGMaskWidget yes
\t\tSchematicTransparency 0
\t\tAxisIconScale 100
\t\tClipInfo 0
\t\tSubMenu AXIS_MENU
\t\tColourClamping no
\t\tClampDivide no
\t\tSceneLinear no
\t\tMatteChannel MatteChnlBlue
\t\tNodeBinStereoMode no
\t\tOverscanMode 0
\t\tOverscanScale 100
\t\tResolutionMode no
\t\tColourSpaceMode no
\t\tFrameOnlyWorkingCam yes
\t\tManipulatorOrientation 0
\t\tAutoImage yes
\t\tAmbientLightingMode yes
\t\tAbmientLightingIntensity 100
\t\tAmbientLightingShading 0
\t\tGMaskTextureSize 9
\t\tLightOpShadeEnableDefault yes
\t\tMiniUITabId 1
\t\tMiniUIObjectListId 0
\t\tMiniUIChildrenListId -1
\t\tSelectiveHUDActive yes
\t\tSelectiveToggleOverlay 1
\t\tSelectveAOVColour 1 0 1
\t\tSelectiveTransparency 50
\t\tSelectiveShowGMask yes
\t\tResSelectorMode 0
\t\tResAdaptativeMode 0
\t\tResScalingMode 1
\t\tResScalingValue 50
\t\tResUnscaledWidth {width}
\t\tResUnscaledHeight {height}
\t\tResSrcPixelRatio 1
\t\tEnd

# node database
ConcreteFileVersion 2
CreationDate {date}
WorldScale 1
PHedronToExternFile \"\""
    )?;
    node(w, "Group", "scene", 0, Some(count))?;
    writeln!(w, "\t}}\nEnd")?;
    for (id, name, cam) in [
        (1, "Default", 0),
        (2, "Perspective", 1000004),
        (3, "Object", 1000007),
    ] {
        node(w, "Camera", name, id, None)?;
        writeln!(w, "\t\tCamChannel\n\t\t{{")?;
        let h = height as f64;
        let z = if id == 3 {
            0.
        } else {
            h / (2. * 20f64.to_radians().tan())
        };
        for (c, v) in [
            ("lookAt", 0.),
            ("position/x", 0.),
            ("position/y", 0.),
            ("position/z", z),
            ("speed", 0.),
            ("rotation/x", 0.),
            ("rotation/y", 0.),
            ("rotation/z", 0.),
            ("distance", z),
            ("interest/x", 0.),
            ("interest/y", 0.),
            ("interest/z", 0.),
            ("int_speed", 0.),
            ("roll", 0.),
            ("fov", 40.),
            ("near", h / 1080.),
            ("far", h * 10000. / 1080.),
            ("lens_distortion/x", 0.),
            ("lens_distortion/y", 0.),
            ("lens_distortion/magnitude", 0.),
            ("lens_distortion/adjustment", 0.),
            ("lens_distortion/anamorph", 1.),
        ] {
            scalar(w, c, v)?;
        }
        writeln!(
            w,
            "\t\tChannelEnd
\t\t}}
\t\tCamLensFitRes 3
\t\tCamLensFilter 1
\t\tCamLensMode 1
\t\tCamMotionPathMode no
\t\tIconVisible yes
\t\tCamMotionPath
\t\t{{"
        )?;
        empty_path(w, "position")?;
        empty_path(w, "poi_path")?;
        writeln!(
            w,
            "\t\t}}
\t\tOrigin 0
\t\tCamIndex {cam}
\t\tCamPhysicalParameters
\t\tPhysicalCameraEnabled no
\t\tFStop FStop_1
\t\tFilm_Type User_Defined
\t\tLookAt
\t\tFlags 30
\t\tLookAtBase"
        )?;
        look_at(w)?;
        writeln!(
            w,
            "\t\tCoNodeFlags\n\t\tCollapsed no\n\t\tCoNodeFlagsEnd\n\t\t}}\n\t}}\nEnd"
        )?;
    }
    Ok(())
}

pub(super) fn node(
    w: &mut impl Write,
    kind: &str,
    name: &str,
    id: usize,
    child: Option<usize>,
) -> Result<()> {
    writeln!(w, "Node {kind}\n\tName {name}\n\tNumber {id}")?;
    if let Some(n) = child {
        if id == 0 {
            for c in (1..=3).chain((0..n).map(|i| 4 + i * 2)) {
                writeln!(w, "\tChild {c}")?;
            }
        } else {
            writeln!(w, "\tChild {n}")?
        }
    }
    let (x, y) = match id {
        0 => (0, 0),
        1..=3 => (193 * (id as i64 - 3), 187),
        _ => {
            let i = (id as i64 - 4) / 2;
            ((i % 8) * 240, -(i / 8) * 350 - (id as i64 % 2) * 125)
        }
    };
    let motion = if kind == "GMask" { "yes" } else { "no" };
    writeln!(
        w,
        "\tMotionPath {motion}\n\tShadowCaster yes\n\tShadowReceiver yes\n\tShadowOnly no\n\tPosX {x}\n\tPosY {y}"
    )?;
    if id == 0 {
        writeln!(w, "\tFlags SCHEMATIC_HIDDEN")?
    }
    if id == 3 {
        writeln!(w, "\tFlags HIDDEN&SCHEMATIC_HIDDEN")?
    }
    writeln!(
        w,
        "\tIsLocked no\n\tIsSoftImported no\n\tOutputsSize 1\n\t0\n\tSpecifics\n\t{{"
    )?;
    Ok(())
}

fn look_at(w: &mut impl Write) -> Result<()> {
    writeln!(
        w,
        "\t\tLookatLinkChannel\n\t\tCurrentShape\n\t\tLookAtNodeIdx -1\n\t\tShapes 0\n\t\tInterpolationType 0\n\t\t}}"
    )?;
    Ok(())
}

fn empty_path(w: &mut impl Write, name: &str) -> Result<()> {
    writeln!(
        w,
        "\t\tPath {name}\n\t\t\tDimension 3\n\t\t\tClosed no\n\t\t\tSize 0\n\t\t\tEnd"
    )?;
    Ok(())
}

pub(super) fn trackable(w: &mut impl Write, mask: bool) -> Result<()> {
    let (mode, transform, flags) = if mask { (6, 14, 3776) } else { (0, 0, 3778) };
    writeln!(
        w,
        "\t\tTrackable
\t\tTrackingMode {mode}
\t\tMediaIdx 0
\t\tUseMediaFX no
\t\tMediaSourceMode 0
\t\tTransModeFlags {transform}
\t\tShapeTrackAlgo 0
\t\tSamplingPrecision 0.85
\t\tShapeTrackFlags {flags}
\t\tShapeFilteringParam 0
\t\tLocalTrackerSize 7
\t\tLocalTrackerMaxNb 100
\t\tLocalTrackerTol 0
\t\t}}"
    )?;
    Ok(())
}

pub(super) fn axis(w: &mut impl Write, p: &Project, i: usize, center: [f64; 2]) -> Result<()> {
    let id = 4 + i * 2;
    node(w, "Axis", &format!("axis{}", i + 1), id, Some(id + 1))?;
    scalar(w, "lookAt", 0.)?;
    scalar(w, "position/x", center[0] - p.width as f64 * 0.5)?;
    scalar(w, "position/y", p.height as f64 * 0.5 - center[1])?;
    scalar(w, "position/z", 0.)?;
    scalar(w, "speed", 0.)?;
    for name in [
        "rotation",
        "scaling",
        "shearing",
        "centre",
        "referencePosition",
        "referenceRotation",
        "referenceScale",
    ] {
        let v = if matches!(name, "scaling" | "referenceScale") {
            100.
        } else {
            0.
        };
        for d in ['x', 'y', 'z'] {
            scalar(w, &format!("{name}/{d}"), v)?;
        }
    }
    scalar(w, "offset", 0.)?;
    writeln!(w, "\t\tChannelEnd")?;
    empty_path(w, "position")?;
    writeln!(
        w,
        "\t\tMBlur yes
\t\tGlobal no
\t\tOrientation 2
\t\tRigSelection 0
\t\tReferenceIsTracking yes
\t\tAutoScale 0
\t\tType 0
\t\tTrackingCamera -1
\t\tInvertMode no
\t\tOpts 0
\t\tPlaneColour 1 1 1
\t\tLookAt"
    )?;
    look_at(w)?;
    trackable(w, false)?;
    writeln!(
        w,
        "\t\tCoNodeFlags\n\t\tCollapsed yes\n\t\tCoNodeFlagsEnd\n\t}}\nEnd"
    )?;
    Ok(())
}

pub(super) fn settings(w: &mut impl Write) -> Result<()> {
    writeln!(
        w,
        "\t\tTrackerCamera -1
\t\tTrackerCameraType TRACK_CAMERA_LEFT
\t\tViewType VIEW_AUTO_FRAME
\t\tCorrelation 0
\t\tComposite 1
\t\tColorBlendModel 0
\t\tColorBlendType 21
\t\tExtrapolation 1
\t\tClosure 1
\t\tCurveColor 0.72 1 0.35
\t\tCurveHandleColor 1 0.74 0.24
\t\tEdgeColor 1 0.6 0
\t\tInactiveColor 0.5 0.5 0.5
\t\tLockedColor 0.75 0 0
\t\tKeyerFgSamplerColor 1 0 0
\t\tKeyerBgSamplerColor 0 1 0
\t\tGradientCurve
\t\t\tCurrent_Shape 1"
    )?;
    let gradient = [0, 50, 100].map(|frame| Sample {
        frame,
        value: (100 - frame) as f64,
        hold: false,
    });
    channel(w, "gradient_curve", 0., &gradient)?;
    writeln!(
        w,
        "\t\t\tShape_End
\t\tVisibility 0
\t\tLassoTolerance 0
\t\tBlendModel 3
\t\tFlameBlendType 0
\t\tGMaskType 0
\t\tPPMode 0
\t\tPolysplineHole no
\t\tLegacySmoothing no
\t\tOpts 2
\t\tDisplaySpline yes
\t\tDisplayVertex yes
\t\tDisplayGradientOutline yes
\t\tDisplayInactive yes
\t\tDisplayLocked yes
\t\tSplineKeyFraming no
\t\tKeyerType 0
\t\tCurrentShape
\t\tSamplersCount 0
\t\tNbKeyers 0
\t\tFlags 0
\t\tShapes 0
\t\tInterpolationType 0
\t\tGroupChannel"
    )?;
    Ok(())
}

pub(super) fn end(w: &mut impl Write, p: &Project, date: &str, count: usize) -> Result<()> {
    writeln!(
        w,
        "ConcreteEnd\nCompassOrder\n\tCount 0\nEnd\n\n# outputs\nCurrentOutputIdx 0\nNumberOfOutputs 1\n\tOptFlags 2\n\tOutputTypeNum 24"
    )?;
    for slot in 0..24 {
        writeln!(w, "\tChnOptFlags {}", if slot == 1 { 3 } else { 0 })?;
    }
    let uid = uuid::Uuid::new_v4();
    let (width, height) = (p.width, p.height);
    let aspect = width as f64 / height as f64;
    let lookup = p.first - 1;
    writeln!(
        w,
        "\tIndex 0
\t\tUuid \"{uid}\"
\t\tName \"output1\"
\t\tActive yes
\t\tCompleteScene yes
\t\tAllMXPost no
\t\tUseGMask yes
\t\tUseLFORAys yes
\t\tMotionBlur yes
\t\tDOF no
\t\tCamera 1000000
\t\tLight -1
\t\tOutputType 1
\t\tPixelFormat 124
\t\tTransparency yes
\t\tUseEmissive yes
\t\tUseAmbient yes
\t\tUseSpecularity yes
\t\tUseReflection yes
\t\tAllowMatteAsBack yes
\t\tMatteBackColor 2
\t\tMotionRange 0
\t\tMotionFDS 0
\t\tMediaMatteIdx 1
\t\tZDepthThreshold 0
\t\tBilateralFilter 0
\t\tMaxZDepth 100
\t\tOutputMode 0
\t\tGMaskBlendType 0
\t\tBackgroundMode 0
\t\tShadowMode 1
\t\tGMaskTransparency 0
\t\tGMaskBlending 1
\t\tGMaskBlendModel 0
\t\tGMaskCorrelation 0
\t\tGMaskColorBlendModel 0
\t\tGMaskColorBlendType 21
\t\tBackgroundColor 0 0 0 1
\t\tUseSSAO no
\t\tSSAORegen yes
\t\tSSAOContrast 1
\t\tSSAORadius 100
\t\tSSAOAttenuation 100
\t\tSSAOAngleBias 30
\t\tSSAOSoftness 8
\t\tSSAOJitterSoftness 1
\t\tSSAONumCamPos 1
\t\tSSAONumSteps 10
\t\tShadingMode yes
\t\tAccumMode 1
\tEnd
UIFocus 5
End

# layers
ActionLayerFileVersion 2
CreationDate {date}

LayerCount 1
Layer 0
\tFrontMode 1
\tMatteMode 0
\tProxyMode yes
\tFrameMode AS_INPUT
\tResWidth {width}
\tResHeight {height}
\tResPixelFormat 124
\tResAspect {aspect:.9}
\tResScanMode SCAN_FORMAT_FRAME
\tImageDataType 4
\tFrontConnectedToMatte no
\tFrontClipName \"\"
\tFrontClipUID 0 0 0
\tMatteClipName \"\"
\tMatteClipUID 0 0 0
\tMediaFxAllocateFlag 3
\tMediaFxAllocateFlag 4
\tMediaFxAllocateFlag 9
\tKeyerPost no
\tEnd
LayerEnd

# multitracks
ActionMTFileVersion 2
CreationDate {date}
Layer 0
\tEnd
MultiTrackEnd

# drawing order
DrawingOrderFileVersion 1.0
CreationDate {date}
LookupTableFrame {lookup}"
    )?;
    for (group, path) in (1..(4 + 2 * count)).chain([0]).enumerate() {
        writeln!(w, "\tLookupTableGroup {group}\n\t\tLookupTableNPath {path}")?;
        if path == 0 || path == 3 {
            writeln!(w, "\t\t\tOutputsSize 0")?;
        } else {
            writeln!(
                w,
                "\t\t\tOutputsSize 1\n\t\t\t\tOutputIndex 0\n\t\t\t\tObjectColor 0\n\t\t\t\tEnd"
            )?;
        }
        writeln!(w, "\t\t\tEnd")?;
    }
    writeln!(w, "LookupAutoKey no\nDrawingOrderEnd")?;
    Ok(())
}
