import Dispatch
import JetlinkKit
import libzstd

/// The warped frame as a comma sends it with Flag.compressed: jetlink/codec.py's
/// 'zstd-hdelta', which a server offers in HELLO_RESP's `frame_codecs`.
///
/// Little-endian: u32 n, u32 size[n], then n zstd frames, each one equal run of
/// whole rows of the image once decompressed. Each row (the image's last axis)
/// went as its differences, out[0] = in[0] and out[i] = in[i] - in[i-1] mod 256,
/// so decoding is a running sum along the row. The chunks decode on threads of
/// their own, each into its own part of the image.
final class FrameDecoder {
  static let codec = "zstd-hdelta"
  /// More chunks than this is no frame a comma sends.
  static let maxChunks = 64

  enum DecodeError: Error, CustomStringConvertible {
    case truncated(Int)
    case chunks(Int)
    case rows(chunk: Int, row: Int)
    case sizes(Int, Int)
    case zstd(chunk: Int, String)
    case length(chunk: Int, got: Int, want: Int)

    var description: String {
      switch self {
      case .truncated(let count): return "a compressed frame of \(count) bytes is shorter than its own head"
      case .chunks(let n): return "a compressed frame of \(n) chunks"
      case .rows(let chunk, let row): return "chunks of \(chunk) bytes are not whole rows of \(row)"
      case .sizes(let sum, let have): return "chunks of \(sum) bytes in all after the head, and \(have) there"
      case .zstd(let chunk, let name): return "chunk \(chunk) does not decompress: \(name)"
      case .length(let chunk, let got, let want): return "chunk \(chunk) decompresses to \(got) bytes, not \(want)"
      }
    }
  }

  /// One decompression context a chunk, kept from frame to frame, and where
  /// each frame's chunks start and fail: a frame allocates nothing.
  private var contexts: [OpaquePointer] = []
  private let offsets = UnsafeMutablePointer<Int>.allocate(capacity: FrameDecoder.maxChunks + 1)
  private let failures = UnsafeMutableBufferPointer<DecodeError?>.allocate(capacity: FrameDecoder.maxChunks)

  init() {
    failures.initialize(repeating: nil)
  }

  deinit {
    for context in contexts { ZSTD_freeDCtx(context) }
    offsets.deallocate()
    _ = failures.deinitialize()
    failures.deallocate()
  }

  /// Decodes `encoded`, exactly one frame's encoding and nothing after it, into
  /// `out`'s `count` bytes, rows of `row` bytes.
  func decode(_ encoded: UnsafeRawBufferPointer, into out: UnsafeMutableRawPointer, count: Int, row: Int) throws {
    guard encoded.count >= 4, let base = encoded.baseAddress else { throw DecodeError.truncated(encoded.count) }
    let n = Int(UInt32(littleEndian: base.loadUnaligned(as: UInt32.self)))
    guard n >= 1, n <= FrameDecoder.maxChunks else { throw DecodeError.chunks(n) }
    let head = 4 + 4 * n
    guard encoded.count >= head else { throw DecodeError.truncated(encoded.count) }
    let each = count / n
    guard each * n == count, row > 0, each % row == 0 else { throw DecodeError.rows(chunk: each, row: row) }
    let offsets = self.offsets
    offsets[0] = head
    for i in 0..<n {
      offsets[i + 1] = offsets[i] + Int(UInt32(littleEndian: base.loadUnaligned(fromByteOffset: 4 + 4 * i, as: UInt32.self)))
    }
    guard offsets[n] == encoded.count else { throw DecodeError.sizes(offsets[n] - head, encoded.count - head) }
    while contexts.count < n {
      guard let context = ZSTD_createDCtx() else { throw DecodeError.zstd(chunk: contexts.count, "no memory for a context") }
      contexts.append(context)
    }

    for i in 0..<n { failures[i] = nil }
    // Each iteration writes only its own chunk of `out` and its own slot of
    // `failures`, with its own context. Off Darwin, concurrentPerform's
    // closure is @Sendable, hence nonisolated(unsafe) for what it captures.
    nonisolated(unsafe) let contexts = self.contexts
    nonisolated(unsafe) let source = base
    nonisolated(unsafe) let out = out
    nonisolated(unsafe) let failed = failures
    nonisolated(unsafe) let starts = offsets
    DispatchQueue.concurrentPerform(iterations: n) { i in
      let dst = out + i * each
      let got = ZSTD_decompressDCtx(contexts[i], dst, each, source + starts[i], starts[i + 1] - starts[i])
      if ZSTD_isError(got) != 0 {
        failed[i] = .zstd(chunk: i, String(cString: ZSTD_getErrorName(got)))
        return
      }
      guard got == each else {
        failed[i] = .length(chunk: i, got: got, want: each)
        return
      }
      FrameDecoder.undelta(dst.assumingMemoryBound(to: UInt8.self), count: each, row: row)
    }
    for i in 0..<n {
      if let failure = failures[i] { throw failure }
    }
  }

  /// Each row's running sum, in place: the delta coding undone.
  static func undelta(_ bytes: UnsafeMutablePointer<UInt8>, count: Int, row: Int) {
    var start = 0
    while start < count {
      var sum: UInt8 = 0
      for i in start..<(start + row) {
        sum &+= bytes[i]
        bytes[i] = sum
      }
      start += row
    }
  }
}

/// The compressed frames a session decoded, for a line in the log now and then.
struct CodecStats {
  /// Frames between log lines: 20 s of a comma's frames.
  static let every = 400
  private(set) var frames = 0
  private var encodedBytes = 0
  private var plainBytes = 0
  private var decodeNs: UInt64 = 0

  /// Adds a frame; the log line once `every` frames are in, which starts the count over.
  mutating func add(encoded: Int, plain: Int, ns: UInt64) -> String? {
    frames += 1
    encodedBytes += encoded
    plainBytes += plain
    decodeNs += ns
    guard frames >= CodecStats.every else { return nil }
    let kb = Double(encodedBytes) / Double(frames) / 1024
    let ratio = Double(plainBytes) / Double(max(1, encodedBytes))
    let ms = Double(decodeNs) / Double(frames) / 1e6
    let line = "\(frames) compressed frames: \(Int(kb.rounded())) KB on average, \(pythonRound(ratio, 2))x, decoded in \(pythonRound(ms, 2)) ms"
    self = CodecStats()
    return line
  }
}
