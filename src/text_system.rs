// SPDX-License-Identifier: Apache-2.0
// Unified Pure-Rust text system adapter for macOS (ISO/IEC 14496-22:2026).
//
// Delegates all shaping, BiDi, fallback, variable-axis, and outline/COLR/bitmap rasterization
// to `gpui_wgpu::UnifiedTextSystem`, while keeping macOS-specific hooks for:
// - CoreText system font URL discovery (`CTFontCollectionCreateMatchingFontDescriptors`, including
//   dynamic Apple Font Assets such as Hiragino and Supplemental fonts)
// - macOS system UI font aliasing (`.SystemUIFont` / `.AppleSystemUIFont` / `.SF NS`)
// - Apple Color Emoji `emjc` (`sbix`) bitmap rasterization via CoreText/CoreGraphics
// - CoreGraphics font-smoothing dilation toggle (`set_font_smoothing` / `glyph_dilation_for_color`)

use std::borrow::Cow;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use cocoa::appkit::CGFloat;
use core_foundation::{
    array::{CFArray, CFArrayRef},
    base::{CFType, TCFType},
    number::CFNumber,
    string::CFString,
};
use core_graphics::{
    base::{CGGlyph, kCGImageAlphaPremultipliedLast},
    color_space::CGColorSpace,
    context::CGContext,
    display::CGPoint,
};
use core_text::{
    font::{kCTFontSystemFontType, new_from_name, new_ui_font_for_language},
    font_collection::CTFontCollectionRef,
    font_descriptor::{CTFontDescriptor, kCTFontOrientationDefault},
};
use gpui::{
    Bounds, DevicePixels, Font, FontId, FontMetrics, FontRun, GlyphId, Hsla, LineLayout,
    MissingGlyphSink, Pixels, PlatformTextSystem, RenderGlyphParams, Result, Rgba, Size,
    TextRenderingMode,
};
use gpui_wgpu::UnifiedTextSystem;

/// macOS text system backed by the cross-platform Pure-Rust `UnifiedTextSystem`.
pub struct MacTextSystem {
    inner: UnifiedTextSystem,
}

impl MacTextSystem {
    /// Create a new `MacTextSystem` with CoreText system-font discovery and `emjc` emoji support.
    pub fn new() -> Self {
        let inner = UnifiedTextSystem::new("Helvetica Neue");
        inner.set_rendering_mode(TextRenderingMode::Grayscale);
        inner.set_synthetic_styles_enabled(true);

        register_macos_system_fonts(&inner);
        register_macos_ui_font(&inner);
        inner.set_emoji_rasterizer(Arc::new(coretext_emoji_rasterizer));

        Self { inner }
    }
}

impl Default for MacTextSystem {
    fn default() -> Self {
        Self::new()
    }
}

impl PlatformTextSystem for MacTextSystem {
    fn add_fonts(&self, fonts: Vec<Cow<'static, [u8]>>) -> Result<()> {
        self.inner.add_fonts(fonts)
    }

    fn set_missing_glyph_sink(&self, sink: Option<Arc<dyn MissingGlyphSink>>) {
        self.inner.set_missing_glyph_sink(sink);
    }

    fn all_font_names(&self) -> Vec<String> {
        self.inner.all_font_names()
    }

    fn font_id(&self, font: &Font) -> Result<FontId> {
        self.inner.font_id(font)
    }

    fn prewarm_fonts(&self, font_ids: &[FontId]) {
        self.inner.prewarm_fonts(font_ids);
    }

    fn font_metrics(&self, font_id: FontId) -> FontMetrics {
        self.inner.font_metrics(font_id)
    }

    fn font_data(&self, font_id: FontId) -> Option<(Arc<Vec<u8>>, u32)> {
        self.inner.font_data(font_id)
    }

    fn font_tables(&self, font_id: FontId, tags: &[[u8; 4]]) -> Option<(Arc<Vec<u8>>, u32)> {
        self.inner.font_tables(font_id, tags)
    }

    fn font_file(&self, font_id: FontId) -> Option<(PathBuf, u32)> {
        self.inner.font_file(font_id)
    }

    fn synthetic_style(&self, font_id: FontId) -> (bool, bool) {
        self.inner.synthetic_style(font_id)
    }

    fn font_variations(&self, font_id: FontId) -> Vec<([u8; 4], f32)> {
        self.inner.font_variations(font_id)
    }

    fn typographic_bounds(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Bounds<f32>> {
        self.inner.typographic_bounds(font_id, glyph_id)
    }

    fn advance(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Size<f32>> {
        self.inner.advance(font_id, glyph_id)
    }

    fn glyph_for_char(&self, font_id: FontId, ch: char) -> Option<GlyphId> {
        self.inner.glyph_for_char(font_id, ch)
    }

    fn glyph_raster_bounds(&self, params: &RenderGlyphParams) -> Result<Bounds<DevicePixels>> {
        self.inner.glyph_raster_bounds(params)
    }

    fn rasterize_glyph(
        &self,
        params: &RenderGlyphParams,
        raster_bounds: Bounds<DevicePixels>,
    ) -> Result<(Size<DevicePixels>, Vec<u8>)> {
        self.inner.rasterize_glyph(params, raster_bounds)
    }

    fn layout_line(&self, text: &str, font_size: Pixels, font_runs: &[FontRun]) -> LineLayout {
        self.inner.layout_line(text, font_size, font_runs)
    }

    fn recommended_rendering_mode(
        &self,
        font_id: FontId,
        font_size: Pixels,
    ) -> TextRenderingMode {
        self.inner.recommended_rendering_mode(font_id, font_size)
    }

    fn glyph_dilation_for_color(&self, color: Hsla) -> u8 {
        if !font_smoothing_allowed_by_user() || !font_smoothing_enabled() {
            return 0;
        }
        let rgba: Rgba = color.into();
        let luminance = 0.2126 * rgba.r + 0.7152 * rgba.g + 0.0722 * rgba.b;
        let level = ((4.0 * luminance) + 0.5).floor() as i32;
        level.clamp(0, 4) as u8
    }
}

/// Enumerates all CoreText-registered font URLs (including dynamic Asset fonts like Hiragino)
/// and memory-maps any files not already discovered by the directory scanner.
fn register_macos_system_fonts(inner: &UnifiedTextSystem) {
    let collection = core_text::font_collection::create_for_all_families();
    // Call directly with `wrap_under_create_rule` to avoid core-text v21's get_descriptors leak.
    unsafe extern "C" {
        fn CTFontCollectionCreateMatchingFontDescriptors(
            collection: CTFontCollectionRef,
        ) -> CFArrayRef;
    }
    let descriptors: Option<CFArray<CTFontDescriptor>> = unsafe {
        let array_ref =
            CTFontCollectionCreateMatchingFontDescriptors(collection.as_concrete_TypeRef());
        if array_ref.is_null() {
            None
        } else {
            Some(CFArray::wrap_under_create_rule(array_ref))
        }
    };
    let Some(descriptors) = descriptors else {
        return;
    };
    for descriptor in descriptors.into_iter() {
        if let Some(path) = descriptor.font_path() {
            let _ = inner.add_system_font_file(&path);
        }
    }
}

/// Registers macOS's system UI font (`.SF NS` / `SFNS.ttf`) and maps GPUI's `.SystemUIFont`
/// / `.AppleSystemUIFont` aliases onto its real family name.
fn register_macos_ui_font(inner: &UnifiedTextSystem) {
    let ui_font = new_ui_font_for_language(kCTFontSystemFontType, 16.0, None);
    let desc = ui_font.copy_descriptor();
    if let Some(path) = desc.font_path() {
        let _ = inner.add_system_font_file(&path);
    }
    let family = ui_font.family_name();
    if !family.is_empty() {
        inner.register_family_alias(".SystemUIFont", &family);
        inner.register_family_alias(".AppleSystemUIFont", &family);
        inner.register_family_alias(".SF NS", &family);
    }
}

/// Rasterizes Apple Color Emoji (`sbix` `emjc` private compression) via CoreText/CoreGraphics.
/// Returns straight-alpha RGBA; `UnifiedTextSystem::rasterize_glyph` converts RGBA -> BGRA.
fn coretext_emoji_rasterizer(
    postscript_name: &str,
    glyph_id: u32,
    ppem: f32,
) -> Option<(i32, i32, u32, u32, Vec<u8>)> {
    if !postscript_name.starts_with("AppleColorEmoji") || ppem <= 0.0 {
        return None;
    }
    let gid = u16::try_from(glyph_id).ok()?;
    let ct_font = new_from_name(postscript_name, f64::from(ppem)).ok()?;
    let rect = ct_font.get_bounding_rects_for_glyphs(kCTFontOrientationDefault, &[gid as CGGlyph]);
    if rect.size.width <= 0.0 || rect.size.height <= 0.0 {
        return None;
    }
    let min_x = rect.origin.x.floor() as i32;
    let min_y = rect.origin.y.floor() as i32;
    let max_x = (rect.origin.x + rect.size.width).ceil() as i32;
    let max_y = (rect.origin.y + rect.size.height).ceil() as i32;
    let width = (max_x - min_x).max(0) as u32;
    let height = (max_y - min_y).max(0) as u32;
    if width == 0 || height == 0 || width > 4096 || height > 4096 {
        return None;
    }

    let mut bytes = vec![0u8; width as usize * height as usize * 4];
    let cx = CGContext::create_bitmap_context(
        Some(bytes.as_mut_ptr() as *mut _),
        width as usize,
        height as usize,
        8,
        width as usize * 4,
        &CGColorSpace::create_device_rgb(),
        kCGImageAlphaPremultipliedLast,
    );
    cx.set_allows_antialiasing(true);
    cx.set_should_antialias(true);
    cx.translate(-min_x as CGFloat, -min_y as CGFloat);
    ct_font.draw_glyphs(&[gid as CGGlyph], &[CGPoint::new(0.0, 0.0)], cx);

    // Unpremultiply alpha (CoreGraphics draws premultiplied RGBA; UnifiedTextSystem swaps R<->B to straight BGRA).
    for px in bytes.chunks_exact_mut(4) {
        let a = px[3];
        if a > 0 && a < 255 {
            let af = f32::from(a) / 255.0;
            px[0] = (f32::from(px[0]) / af).round().clamp(0.0, 255.0) as u8;
            px[1] = (f32::from(px[1]) / af).round().clamp(0.0, 255.0) as u8;
            px[2] = (f32::from(px[2]) / af).round().clamp(0.0, 255.0) as u8;
        }
    }

    Some((min_x, max_y, width, height, bytes))
}

/// Whether glyphs report CoreGraphics font-smoothing dilation (see [`set_font_smoothing`]).
static FONT_SMOOTHING: AtomicBool = AtomicBool::new(true);

/// Turn macOS font-smoothing dilation on or off (kept for compatibility with ibisOffice's
/// export/visual-comparison pipeline).
pub fn set_font_smoothing(enabled: bool) {
    FONT_SMOOTHING.store(enabled, Ordering::Relaxed);
}

fn font_smoothing_enabled() -> bool {
    FONT_SMOOTHING.load(Ordering::Relaxed)
}

fn font_smoothing_allowed_by_user() -> bool {
    static ALLOWED: OnceLock<bool> = OnceLock::new();
    *ALLOWED.get_or_init(|| {
        use core_foundation_sys::preferences::{
            CFPreferencesCopyAppValue, kCFPreferencesCurrentApplication,
        };

        let key = CFString::new("AppleFontSmoothing");
        let value_ref = unsafe {
            CFPreferencesCopyAppValue(key.as_concrete_TypeRef(), kCFPreferencesCurrentApplication)
        };
        if value_ref.is_null() {
            return true;
        }
        let value = unsafe { CFType::wrap_under_create_rule(value_ref) };
        let Some(number) = value.downcast_into::<CFNumber>() else {
            return true;
        };
        number.to_i64() != Some(0)
    })
}
