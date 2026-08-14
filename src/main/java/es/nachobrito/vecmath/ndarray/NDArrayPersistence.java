/*
 *    Copyright 2025 Nacho Brito
 *
 *    Licensed under the Apache License, Version 2.0 (the "License");
 *    you may not use this file except in compliance with the License.
 *    You may obtain a copy of the License at
 *
 *        http://www.apache.org/licenses/LICENSE-2.0
 *
 *    Unless required by applicable law or agreed to in writing, software
 *    distributed under the License is distributed on an "AS IS" BASIS,
 *    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *    See the License for the specific language governing permissions and
 *    limitations under the License.
 */

package es.nachobrito.vecmath.ndarray;

import java.io.EOFException;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Interface providing static methods for persisting and loading {@link NDArray} instances.
 *
 * @author nacho
 */
interface NDArrayPersistence {
  Logger LOG = LoggerFactory.getLogger(NDArrayPersistence.class);

  record PersistedData(long[] lengths, MemorySegment values, Arena arena) {}

  /**
   * Reads NDArray shape and data from a binary file.
   *
   * @param path target file path
   * @return the read dimensions, memory segment, and allocated arena
   * @throws IOException if an I/O error occurs
   */
  static PersistedData read(Path path) throws IOException {
    LOG.info("Reading {}", path.toString());
    try (var channel = FileChannel.open(path, StandardOpenOption.READ)) {
      ByteBuffer rankBuf = ByteBuffer.allocate(Integer.BYTES);
      readFully(channel, rankBuf);
      rankBuf.flip();
      int rank = rankBuf.getInt();
      if (rank <= 0) {
        throw new IllegalArgumentException("Invalid rank in file: " + rank);
      }
      LOG.info("\tRank: {}", rank);
      ByteBuffer lengthsBuf = ByteBuffer.allocate(rank * Long.BYTES);
      readFully(channel, lengthsBuf);
      lengthsBuf.flip();
      long[] lengths = new long[rank];
      long size = 1;
      for (int i = 0; i < rank; i++) {
        lengths[i] = lengthsBuf.getLong();
        if (lengths[i] <= 0) {
          throw new IllegalArgumentException("Invalid dimension size in file: " + lengths[i]);
        }
        size *= lengths[i];
      }
      LOG.info("\tShape: {}", Arrays.toString(lengths));

      Arena arena = Arena.ofConfined();
      MemorySegment values = arena.allocate(ValueLayout.JAVA_FLOAT, size);

      long totalBytes = values.byteSize();
      LOG.info("\tTotalBytes: {}", totalBytes);
      long chunkSize = 1L << 30; // 1 GB chunks
      long offset = 0;
      while (offset < totalBytes) {
        long currentChunkSize = Math.min(chunkSize, totalBytes - offset);
        ByteBuffer dataBuf = values.asSlice(offset, currentChunkSize).asByteBuffer();
        readFully(channel, dataBuf);
        offset += currentChunkSize;
      }
      LOG.info("\tData read completed successfully.");
      return new PersistedData(lengths, values, arena);
    }
  }

  /**
   * Writes the NDArray shape dimensions and data segment to a binary file.
   *
   * @param path target file path
   * @param lengths array of dimension lengths
   * @param values memory segment containing float values
   * @throws IOException if an I/O error occurs
   */
  static void write(Path path, long[] lengths, MemorySegment values) throws IOException {
    LOG.info("Writing shape {} to {}", Arrays.toString(lengths), path.toString());
    try (var channel =
        FileChannel.open(
            path,
            StandardOpenOption.CREATE,
            StandardOpenOption.WRITE,
            StandardOpenOption.TRUNCATE_EXISTING)) {
      int rank = lengths.length;
      ByteBuffer headerBuf = ByteBuffer.allocate(Integer.BYTES + rank * Long.BYTES);
      headerBuf.putInt(rank);
      for (long len : lengths) {
        headerBuf.putLong(len);
      }
      headerBuf.flip();
      while (headerBuf.hasRemaining()) {
        channel.write(headerBuf);
      }

      long totalBytes = values.byteSize();
      LOG.info("\tHeader written successfully. Writting {} total bytes of data", totalBytes);
      long chunkSize = 1L << 30; // 1 GB chunks
      long offset = 0;
      while (offset < totalBytes) {
        long currentChunkSize = Math.min(chunkSize, totalBytes - offset);
        ByteBuffer dataBuf = values.asSlice(offset, currentChunkSize).asByteBuffer();
        while (dataBuf.hasRemaining()) {
          channel.write(dataBuf);
        }
        offset += currentChunkSize;
      }
    }
  }

  private static void readFully(FileChannel channel, ByteBuffer buf) throws IOException {
    while (buf.hasRemaining()) {
      int bytesRead = channel.read(buf);
      if (bytesRead == -1) {
        throw new EOFException("Unexpected end of file while reading NDArray");
      }
    }
  }
}
