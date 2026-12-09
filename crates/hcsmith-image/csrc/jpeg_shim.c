/* hcsmith-image: libjpeg(-turbo) shim with the settings of Blender 5.2
 * source/blender/imbuf/intern/format_jpeg.cc (ibJpegImageFromCinfo, init_jpeg, write_jpeg).
 *
 * Decode: dct_method = JDCT_FLOAT, default (fancy) upsampling, YCCK -> CMYK.
 * Encode: jpeg_set_defaults, dct_method = JDCT_FLOAT, jpeg_set_quality(q, TRUE), the "NeoGeo"
 * APP1 marker with the quality.
 * The caller frees buffers with hcs_jpeg_free. Errors return a non-zero value and a message. */
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <jpeglib.h>

struct hcs_err {
  struct jpeg_error_mgr pub;
  jmp_buf jb;
  char msg[JMSG_LENGTH_MAX];
};

static void hcs_error_exit(j_common_ptr cinfo)
{
  struct hcs_err *e = (struct hcs_err *)cinfo->err;
  (*cinfo->err->format_message)(cinfo, e->msg);
  longjmp(e->jb, 1);
}

static void hcs_output_message(j_common_ptr cinfo)
{
  (void)cinfo;
}

void hcs_jpeg_free(void *p)
{
  free(p);
}

/* Decode to top-down rows with `*out_comps` components (1, 3 or 4 = CMYK). */
int hcs_jpeg_decode(const unsigned char *data,
                    unsigned long size,
                    unsigned char **out,
                    int *out_w,
                    int *out_h,
                    int *out_comps,
                    char *errbuf,
                    int errlen)
{
  struct jpeg_decompress_struct cinfo;
  struct hcs_err jerr;
  unsigned char *volatile buf = NULL;
  memset(&cinfo, 0, sizeof(cinfo));
  cinfo.err = jpeg_std_error(&jerr.pub);
  jerr.pub.error_exit = hcs_error_exit;
  jerr.pub.output_message = hcs_output_message;
  jerr.msg[0] = 0;
  if (setjmp(jerr.jb)) {
    if (errbuf && errlen > 0) {
      snprintf(errbuf, (size_t)errlen, "%s", jerr.msg);
    }
    jpeg_destroy_decompress(&cinfo);
    free(buf);
    return 1;
  }
  jpeg_create_decompress(&cinfo);
  jpeg_mem_src(&cinfo, data, size);
  cinfo.dct_method = JDCT_FLOAT;
  jpeg_save_markers(&cinfo, JPEG_COM, 0xffff);
  if (jpeg_read_header(&cinfo, FALSE) != JPEG_HEADER_OK) {
    jpeg_destroy_decompress(&cinfo);
    if (errbuf && errlen > 0) {
      snprintf(errbuf, (size_t)errlen, "no JPEG header");
    }
    return 2;
  }
  if (cinfo.jpeg_color_space == JCS_YCCK) {
    cinfo.out_color_space = JCS_CMYK;
  }
  jpeg_start_decompress(&cinfo);
  const int depth = cinfo.output_components;
  const size_t stride = (size_t)cinfo.output_width * (size_t)depth;
  buf = (unsigned char *)malloc(stride * cinfo.output_height + 1);
  if (!buf) {
    jpeg_destroy_decompress(&cinfo);
    return 3;
  }
  while (cinfo.output_scanline < cinfo.output_height) {
    JSAMPROW row = buf + stride * cinfo.output_scanline;
    jpeg_read_scanlines(&cinfo, &row, 1);
  }
  *out_w = (int)cinfo.output_width;
  *out_h = (int)cinfo.output_height;
  *out_comps = depth;
  jpeg_finish_decompress(&cinfo);
  jpeg_destroy_decompress(&cinfo);
  *out = buf;
  return 0;
}

/* Encode top-down rows with `comps` components (1 = gray, 3 = RGB). */
int hcs_jpeg_encode(const unsigned char *rows,
                    int w,
                    int h,
                    int comps,
                    int quality,
                    unsigned char **out,
                    unsigned long *out_size,
                    char *errbuf,
                    int errlen)
{
  struct jpeg_compress_struct cinfo;
  struct hcs_err jerr;
  unsigned char *mem = NULL;
  unsigned long mem_size = 0;
  memset(&cinfo, 0, sizeof(cinfo));
  cinfo.err = jpeg_std_error(&jerr.pub);
  jerr.pub.error_exit = hcs_error_exit;
  jerr.pub.output_message = hcs_output_message;
  jerr.msg[0] = 0;
  if (setjmp(jerr.jb)) {
    if (errbuf && errlen > 0) {
      snprintf(errbuf, (size_t)errlen, "%s", jerr.msg);
    }
    jpeg_destroy_compress(&cinfo);
    free(mem);
    return 1;
  }
  jpeg_create_compress(&cinfo);
  jpeg_mem_dest(&cinfo, &mem, &mem_size);
  cinfo.image_width = (JDIMENSION)w;
  cinfo.image_height = (JDIMENSION)h;
  cinfo.in_color_space = comps == 1 ? JCS_GRAYSCALE : JCS_RGB;
  cinfo.input_components = comps == 1 ? 1 : 3;
  jpeg_set_defaults(&cinfo);
  cinfo.dct_method = JDCT_FLOAT;
  jpeg_set_quality(&cinfo, quality, TRUE);
  jpeg_start_compress(&cinfo, TRUE);
  /* Blender: "NeoGeo" + NeoGeo_Word {type, ...} with the quality, 10 bytes. */
  unsigned char neogeo[10] = {'N', 'e', 'o', 'G', 'e', 'o', 0, 0, 0, 0};
  {
    /* NeoGeo_Word: uchar pad1, pad2, pad3, quality (struct order in format_jpeg.cc). */
    neogeo[9] = (unsigned char)quality;
  }
  jpeg_write_marker(&cinfo, 0xe1, neogeo, 10);
  const size_t stride = (size_t)w * (size_t)cinfo.input_components;
  while (cinfo.next_scanline < cinfo.image_height) {
    JSAMPROW row = (JSAMPROW)(rows + stride * cinfo.next_scanline);
    jpeg_write_scanlines(&cinfo, &row, 1);
  }
  jpeg_finish_compress(&cinfo);
  jpeg_destroy_compress(&cinfo);
  *out = mem;
  *out_size = mem_size;
  return 0;
}

/* ---- WebP (libwebp), like the OIIO 3.1 WebP reader that Blender uses (webpinput.cpp):
 * RGB when the file has no alpha, else RGBA (straight alpha: Blender asks for
 * oiio:UnassociatedAlpha = 1). Default decoder options (fancy upsampling). */
#include <webp/decode.h>

int hcs_webp_decode(const unsigned char *data,
                    unsigned long size,
                    unsigned char **out,
                    int *out_w,
                    int *out_h,
                    int *out_comps)
{
  WebPBitstreamFeatures f;
  if (WebPGetFeatures(data, (size_t)size, &f) != VP8_STATUS_OK) {
    return 1;
  }
  if (f.has_animation) {
    return 2;
  }
  const int comps = f.has_alpha ? 4 : 3;
  const size_t stride = (size_t)f.width * (size_t)comps;
  const size_t total = stride * (size_t)f.height;
  unsigned char *buf = (unsigned char *)malloc(total + 1);
  if (!buf) {
    return 3;
  }
  uint8_t *ok = comps == 4 ? WebPDecodeRGBAInto(data, (size_t)size, buf, total, (int)stride) :
                             WebPDecodeRGBInto(data, (size_t)size, buf, total, (int)stride);
  if (!ok) {
    free(buf);
    return 4;
  }
  *out = buf;
  *out_w = f.width;
  *out_h = f.height;
  *out_comps = comps;
  return 0;
}
