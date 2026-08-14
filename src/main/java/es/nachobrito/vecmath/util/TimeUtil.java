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

package es.nachobrito.vecmath.util;

import java.time.Duration;
import java.time.LocalDateTime;

/**
 * @author nacho
 */
public interface TimeUtil {
  static String getHumanReadableDuration(LocalDateTime t0, LocalDateTime t1) {
    var duration = Duration.between(t0, t1);
    if (duration.toSeconds() < 1) {
      return "%dms".formatted(duration.toMillis());
    }
    return duration.toString().substring(2).replaceAll("(\\d[HMS])(?!$)", "$1 ").toLowerCase();
  }
}
