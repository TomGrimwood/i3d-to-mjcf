//! Textures to PNG. A DDS carries its own mip chain, so a size cap is just
//! the first mip that fits.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};

#[derive(Clone, Copy, Debug)]
enum Format {
    Bc1,
    Bc2,
    Bc3,
    Bc4,
    Bc5,
    Bc7,
}

impl Format {
    const fn block_bytes(self) -> usize {
        match self {
            Self::Bc1 | Self::Bc4 => 8,
            _ => 16,
        }
    }
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn dds_format(raw: &[u8]) -> Result<(Format, usize)> {
    let four_cc = &raw[84..88];
    Ok(match four_cc {
        b"DXT1" => (Format::Bc1, 128),
        b"DXT2" | b"DXT3" => (Format::Bc2, 128),
        b"DXT4" | b"DXT5" => (Format::Bc3, 128),
        b"ATI1" | b"BC4U" => (Format::Bc4, 128),
        b"ATI2" | b"BC5U" => (Format::Bc5, 128),
        b"DX10" => {
            ensure!(raw.len() >= 148, "truncated DX10 header");
            let format = match u32_at(raw, 128) {
                70..=72 => Format::Bc1,
                73..=75 => Format::Bc2,
                76..=78 => Format::Bc3,
                79..=81 => Format::Bc4,
                82..=84 => Format::Bc5,
                97..=99 => Format::Bc7,
                other => bail!("DXGI format {other} is not handled"),
            };
            (format, 148)
        }
        other => bail!("pixel format {:?} is not handled", String::from_utf8_lossy(other)),
    })
}

/// An image, four bytes a pixel, first row first.
#[derive(Clone, Debug)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
}

impl Image {
    /// Turn it upside down.
    pub fn flip(&mut self) {
        let row = self.width * 4;
        let mut flipped = Vec::with_capacity(self.rgba.len());
        for line in self.rgba.chunks_exact(row).rev() {
            flipped.extend_from_slice(line);
        }
        self.rgba = flipped;
    }

    /// Whether the texel under `uv` (wrapping) is opaque.
    #[must_use]
    pub fn opaque(&self, u: f32, v: f32, threshold: u8) -> bool {
        let x = (u.rem_euclid(1.0) * self.width as f32) as usize % self.width;
        let y = (v.rem_euclid(1.0) * self.height as f32) as usize % self.height;
        self.rgba[(y * self.width + x) * 4 + 3] >= threshold
    }

    /// Lay it over a solid colour, leaving it opaque.
    pub fn over(&mut self, rgb: [f64; 3]) {
        for pixel in self.rgba.as_chunks_mut::<4>().0 {
            let a = f64::from(pixel[3]) / 255.0;
            for c in 0..3 {
                let under = rgb[c] * 255.0;
                pixel[c] = (f64::from(pixel[c]) * a + under * (1.0 - a)).round() as u8;
            }
            pixel[3] = 255;
        }
    }

    /// Write as a PNG, without alpha if it has none to speak of.
    ///
    /// # Errors
    /// The file cannot be written.
    pub fn save(&self, path: &Path) -> Result<()> {
        let file = std::fs::File::create(path).with_context(|| format!("create {}", path.display()))?;
        let mut encoder = png::Encoder::new(
            std::io::BufWriter::new(file),
            u32::try_from(self.width)?,
            u32::try_from(self.height)?,
        );
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        if self.rgba.as_chunks::<4>().0.iter().all(|p| p[3] == 255) {
            encoder.set_color(png::ColorType::Rgb);
            let rgb: Vec<u8> = self.rgba.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
            encoder.write_header()?.write_image_data(&rgb)?;
        } else {
            encoder.set_color(png::ColorType::Rgba);
            encoder.write_header()?.write_image_data(&self.rgba)?;
        }
        Ok(())
    }
}

/// Read a DDS at the largest mip no bigger than `max_size`, or a PNG whole.
///
/// # Errors
/// Unreadable or of a format not handled.
pub fn load(source: &Path, max_size: usize) -> Result<Image> {
    let raw = std::fs::read(source).with_context(|| format!("read {}", source.display()))?;
    let is_dds = source.extension().is_some_and(|e| e.eq_ignore_ascii_case("dds"));
    let image = if is_dds { decode_dds(&raw, max_size) } else { decode_png(&raw) };
    image.with_context(|| format!("decode {}", source.display()))
}

fn decode_png(raw: &[u8]) -> Result<Image> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(raw));
    decoder.set_transformations(png::Transformations::normalize_to_color8() | png::Transformations::ALPHA);
    let mut reader = decoder.read_info()?;
    let mut buffer = vec![0; reader.output_buffer_size().context("image too large")?];
    let info = reader.next_frame(&mut buffer)?;
    buffer.truncate(info.buffer_size());
    Ok(Image { width: info.width as usize, height: info.height as usize, rgba: buffer })
}

fn decode_dds(raw: &[u8], max_size: usize) -> Result<Image> {
    ensure!(raw.len() >= 128 && &raw[..4] == b"DDS ", "not a DDS");
    let (mut height, mut width) = (u32_at(raw, 12) as usize, u32_at(raw, 16) as usize);
    let mips = (u32_at(raw, 28) as usize).max(1);
    let (format, mut offset) = dds_format(raw)?;
    ensure!(width > 0 && height > 0, "empty image");

    let size = |w: usize, h: usize| w.div_ceil(4) * h.div_ceil(4) * format.block_bytes();
    let mut level = 0;
    while level + 1 < mips && width.max(height) > max_size {
        offset += size(width, height);
        width = (width / 2).max(1);
        height = (height / 2).max(1);
        level += 1;
    }
    let data = raw
        .get(offset..offset + size(width, height))
        .context("DDS shorter than its mip chain")?;

    let mut pixels = vec![0u32; width * height];
    let decoded = match format {
        Format::Bc1 => texture2ddecoder::decode_bc1(data, width, height, &mut pixels),
        Format::Bc2 => texture2ddecoder::decode_bc2(data, width, height, &mut pixels),
        Format::Bc3 => texture2ddecoder::decode_bc3(data, width, height, &mut pixels),
        Format::Bc4 => texture2ddecoder::decode_bc4(data, width, height, &mut pixels),
        Format::Bc5 => texture2ddecoder::decode_bc5(data, width, height, &mut pixels),
        Format::Bc7 => texture2ddecoder::decode_bc7(data, width, height, &mut pixels),
    };
    decoded.map_err(|e| anyhow::anyhow!("decode: {e}"))?;

    // The decoder packs each pixel as 0xAARRGGBB.
    let mut rgba = Vec::with_capacity(width * height * 4);
    for p in pixels {
        rgba.extend_from_slice(&[(p >> 16) as u8, (p >> 8) as u8, p as u8, (p >> 24) as u8]);
    }
    Ok(Image { width, height, rgba })
}

/// Write `source` as a PNG at `dest`, at most `max_size` on a side for a DDS.
///
/// # Errors
/// Unreadable or of a format not handled.
pub fn convert(source: &Path, dest: &Path, max_size: usize) -> Result<()> {
    let is_dds = source
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("dds"));
    if !is_dds {
        std::fs::copy(source, dest).with_context(|| format!("copy {}", source.display()))?;
        return Ok(());
    }
    let mut image = load(source, max_size)?;
    // MuJoCo draws colour only.
    image.rgba.as_chunks_mut::<4>().0.iter_mut().for_each(|p| p[3] = 255);
    image.save(dest)
}
